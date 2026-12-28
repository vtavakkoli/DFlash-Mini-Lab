"""Per-tile sparse DCT support, sparse execution, and matched controls."""
import importlib.util
import unittest
from argparse import Namespace
from pathlib import Path
from experiments.qwen.qwen_v234_sparse import topk_indices,index_storage_bytes,make_sparse_linear,spectralize_sparse
from experiments.qwen.qwen_v23_spectral import SpectralConfig
from experiments.qwen.run_qwen_v234 import Experiment
from experiments.qwen.run_qwen_v234_all import make_tasks
from experiments.qwen.run_qwen_v21 import summarize
from experiments.qwen.run_qwen_v20 import Config
import test_qwen_v21 as previous


class SparseControls(unittest.TestCase):
    def test_individual_topk_and_index_storage(self):
        self.assertEqual(topk_indices([0,-3,2,3,-1],2),[1,3])
        self.assertEqual(topk_indices([1,1,1],2),[0,1])
        self.assertEqual(topk_indices([1,0,9,0,4],2),[2,4])
        self.assertEqual(index_storage_bytes(8),1)
        self.assertEqual(index_storage_bytes(16),1)
        self.assertEqual(index_storage_bytes(32),2)
        with self.assertRaises(ValueError):
            index_storage_bytes(33)
        with self.assertRaises(ValueError):
            topk_indices([1],2)

    def test_summary_comparison(self):
        simulator=previous.LatentTests()
        _,b=simulator.simulate("good",Config(width=1))
        _,s=simulator.simulate("good")
        row={"baseline":b,"v20":b,"baseline_correct":True,
             "v20_exact":True,"v20_correct":True}
        for m in Experiment.methods:
            row[m]=s if m=="v23_4" else b
            row[m+"_exact"]=row[m+"_correct"]=True
        summary=summarize([row],["v20",*Experiment.methods],1,"generation")
        Experiment.add_summary(summary)
        self.assertTrue(summary["v23_4"]["eligible_for_sparse_speedup_claim"])
        self.assertGreater(summary["v23_4"]["speedup_vs_v23_2"],1)
        row["v23_2_exact"]=False
        summary=summarize([row],["v20",*Experiment.methods],1,"generation")
        Experiment.add_summary(summary)
        self.assertFalse(summary["v23_4"]["eligible_for_sparse_speedup_claim"])

    def test_launcher(self):
        a=Namespace(python="python",dtype="float32",denoise_steps=1,teacher_tokens=32768,
                   train_steps=1000,finetune_steps=1000,calibration_steps=300,
                   train_tokens=1024,latent_only=True,mode="full",
                   spectral_block=8,spectral_rank=4,spectral_bits=8,head_output_rank=0,
                   frequency_penalty=1.,prefix_decay=.7,block=4,batch_size=32,
                   activation_examples=1024,min_validation_examples=2000,
                   latent_samples=2,suites=["generation","fast"],sparse_backend="auto")
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual([x[0] for x in tasks],["v23_4-train","v23_4-generation","v23_4-fast","v23_4-latent-only-generation"])
        for _,cmd in tasks:
            self.assertIn("run_qwen_v234.py",cmd)
            self.assertEqual(cmd[cmd.index("--checkpoint")+1],"logs/test/v23_4-latent.pt")
            self.assertEqual(cmd[cmd.index("--sparse-backend")+1],"auto")


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class SparseTorch(unittest.TestCase):
    def test_coo_math_gradients_and_frozen_roundtrip(self):
        import torch
        torch.manual_seed(234)
        layer=make_sparse_linear(11,17,8,4,4,backend="coo")
        w=torch.randn(17,11)
        layer.initialize(w)
        x=torch.randn(2,3,11,requires_grad=True)
        y=layer(x)
        codes,scales=layer.quantize(layer.coefficients)
        vals=layer.dequantize(codes,scales)
        # Reconstruct a dense reference ONLY in the unit test.
        tiles=torch.zeros(3,2,64)
        tiles.scatter_(-1,layer.positions.long(),vals)
        dense_tiles=torch.einsum("ab,ghad,dc->ghbc",layer.basis,tiles.reshape(3,2,8,8),layer.basis)
        reference=dense_tiles.permute(0,2,1,3).reshape(24,16)[:17,:11]
        expected=torch.nn.functional.linear(x,reference,layer.bias)
        self.assertTrue(torch.allclose(y,expected,rtol=2e-5,atol=2e-5))
        y.square().sum().backward()
        self.assertIsNotNone(layer.coefficients.grad)
        self.assertTrue(torch.isfinite(layer.coefficients.grad).all().item())
        self.assertIsNotNone(x.grad)
        layer.freeze()
        self.assertTrue(torch.allclose(layer(x),expected,rtol=2e-5,atol=2e-5))
        self.assertFalse(hasattr(layer,"coefficients"))
        self.assertEqual(layer.positions.dtype,torch.uint8)
        self.assertNotIn("matrix",layer.state_dict())
        report=layer.report()
        self.assertEqual(report["topk_per_tile"],16)
        self.assertEqual(report["encoded_index_bytes"],3*2*16)
        self.assertEqual(report["encoded_weight_bytes"],3*2*(16+16+4))
        restored=make_sparse_linear(11,17,8,4,4,frozen=True,backend="auto")
        restored.load_state_dict(layer.state_dict())
        restored.refresh()
        self.assertTrue(torch.allclose(restored(x),layer(x),rtol=2e-5,atol=2e-5))
        self.assertIn(restored.report()["sparse_backend"],("csr","coo"))
        self.assertIsNone(restored.order)
        self.assertIsNone(restored.coordinates)

    def test_unrestricted_topk_energy(self):
        import torch
        from experiments.qwen.qwen_v23_spectral import dct_rows
        layer=make_sparse_linear(8,8,8,2,2,bias=False,backend="coo")
        c=torch.tensor(dct_rows(8,8))
        f=torch.zeros(8,8)
        f[7,6]=5.; f[1,5]=3.; f[6,1]=-2.; f[2,7]=1.; f[0,0]=.5
        layer.initialize(c.T@f@c)
        self.assertEqual(layer.positions.long().flatten().tolist(),[13,23,49,62])
        self.assertAlmostEqual(layer.initial_projection_diagnostics["retained_energy_fraction"],
                               (25+9+4+1)/(25+9+4+1+.25),places=5)
        layer.freeze()
        self.assertEqual(layer.report()["runtime_nnz"],4)

    def test_drafter_training_and_checkpoint(self):
        import torch
        from experiments.qwen.qwen_v21_latent import make_model
        net=spectralize_sparse(make_model(24,16,4,dim=16,zdim=4,layers=1,prefix_decay=.7),
                                SpectralConfig(),backend="coo")
        h=torch.randn(3,24); a=torch.randint(16,(3,)); y=torch.randint(17,(3,4))
        loss,_=net.train_loss(h,a,y,.01,1.)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(net.out.coefficients.grad)
        self.assertIsNotNone(net.context[1].coefficients.grad)
        net.eval()
        with torch.no_grad():
            ids,f,aux=net.propose_batch(h,a)
            net.context[1].freeze(); net.out.freeze()
            ids2,f2,aux2=net.propose_batch(h,a)
            self.assertTrue(torch.equal(ids,ids2))
            self.assertTrue(torch.allclose(f,f2,rtol=2e-5,atol=2e-5))
            self.assertTrue(torch.allclose(aux,aux2,rtol=2e-5,atol=2e-5))


if __name__=="__main__":
    unittest.main()
