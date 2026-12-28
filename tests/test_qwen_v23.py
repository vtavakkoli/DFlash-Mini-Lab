"""DCT, quantized coefficient storage and exact-verification controls."""
import importlib.util
import math
import unittest
from argparse import Namespace
from pathlib import Path

from experiments.qwen.qwen_v23_spectral import (dct_rows,layout,SpectralConfig,make_spectral_linear,
                               replace_linear,spectralize,refresh_spectral,freeze_spectral)
from experiments.qwen.run_qwen_v23 import Experiment
from experiments.qwen.run_qwen_v23_all import make_tasks
from experiments.qwen.run_qwen_v21 import summarize
from experiments.qwen.run_qwen_v20 import Config
import test_qwen_v21 as previous


class SpectralControls(unittest.TestCase):
    def test_dct_orthonormality(self):
        basis=dct_rows(8,8)
        for i in range(8):
            for j in range(8):
                self.assertAlmostEqual(sum(x*y for x,y in zip(basis[i],basis[j])),
                                       float(i==j),places=12)
        # Constant input has only a DC component.
        values=[sum(row) for row in basis]
        self.assertAlmostEqual(values[0],math.sqrt(8),places=12)
        self.assertTrue(all(abs(x)<1e-12 for x in values[1:]))

    def test_layout_and_config(self):
        d=layout(128,256,8,4,4)
        self.assertEqual(d["spectral_elements"],8192)
        self.assertEqual(d["dense_elements"],32768)
        self.assertEqual(layout(11,17,8,4,8)["in_pad"],5)
        self.assertEqual(layout(11,17,8,4,8)["out_pad"],7)
        for kwargs in ({"rank":9},{"bits":9},{"bits":1},{"frequency_penalty":float("nan")},
                       {"head_output_rank":9},{"block":1}):
            with self.assertRaises(ValueError):
                SpectralConfig(**kwargs)

    def test_launcher(self):
        a=Namespace(python="python",dtype="float32",train_tokens=1024,teacher_tokens=16384,
                   train_steps=400,calibration_steps=120,mode="full",denoise_steps=1,latent_only=True)
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual(tasks[0][0],"v23-train")
        self.assertEqual(len(tasks),6)
        self.assertEqual(tasks[0][1][tasks[0][1].index("--finetune-steps")+1],"400")
        for _,cmd in tasks[1:]:
            self.assertIn("--reuse-checkpoint",cmd)
            self.assertIn("--compare-v19",cmd)
            self.assertEqual(cmd[cmd.index("--checkpoint")+1],"logs/test/v23-latent.pt")
        self.assertIn("--source",tasks[-1][1])
        a.mode="smoke"
        for _,cmd in make_tasks(a,Path("logs/test"))[1:]:
            self.assertEqual(cmd[cmd.index("--limit")+1],"2")
            self.assertEqual(cmd[cmd.index("--tokens")+1],"64")

    def test_summary_filters(self):
        simulator=previous.LatentTests()
        _,b=simulator.simulate("good",Config(width=1))
        _,s=simulator.simulate("good")
        row={"baseline":b,"v20":b,"v21":b,"v23":s,"v23_ptq":b,
             "baseline_correct":True}
        for m in ("v20","v21","v23","v23_ptq"):
            row[m+"_exact"]=True
            row[m+"_correct"]=True
        summary=summarize([row],["v20","v21","v23","v23_ptq"],1,"generation")
        Experiment.add_summary(summary)
        self.assertTrue(summary["v23"]["eligible_for_spectral_speedup_claim"])
        self.assertGreater(summary["v23"]["speedup_vs_v21"],1)
        row["v21_exact"]=False
        summary=summarize([row],["v20","v21","v23","v23_ptq"],1,"generation")
        Experiment.add_summary(summary)
        self.assertFalse(summary["v23"]["eligible_for_spectral_speedup_claim"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class SpectralTorch(unittest.TestCase):
    def test_frequency_matmul_matches_explicit_reconstruction(self):
        import torch
        torch.manual_seed(23)
        dense=torch.nn.Linear(11,17)
        cfg=SpectralConfig()
        net=replace_linear(dense,cfg,rank_out=4)
        x=torch.randn(2,3,11)
        y=net(x)
        codes,scales=net.quantize(net.coefficients)
        coeff=net.dequantize(codes,scales)
        tiles=torch.einsum("ab,ghad,dc->ghbc",net.output_basis,coeff,net.input_basis)
        w=tiles.permute(0,2,1,3).reshape(24,16)[:17,:11]
        expected=torch.nn.functional.linear(x,w,net.bias)
        self.assertTrue(torch.allclose(y,expected,rtol=1e-5,atol=1e-6))
        y.square().sum().backward()
        self.assertIsNotNone(net.coefficients.grad)
        self.assertTrue(torch.isfinite(net.coefficients.grad).all().item())
        net.freeze()
        self.assertTrue(torch.allclose(net(x),expected,rtol=1e-5,atol=1e-6))
        self.assertFalse(hasattr(net,"coefficients"))
        self.assertEqual(net.codes.dtype,torch.int8)
        self.assertNotIn("packed",net.state_dict())
        self.assertNotIn("input_basis",net.state_dict())
        restored=make_spectral_linear(11,17,8,4,4,frozen=True)
        restored.load_state_dict(net.state_dict())
        restored.refresh()
        self.assertTrue(torch.equal(restored.codes,net.codes))
        self.assertTrue(torch.allclose(restored(x),net(x),atol=1e-6,rtol=1e-5))

    def test_full_rank_dct_retains_energy(self):
        import torch
        dense=torch.nn.Linear(16,16,bias=False)
        net=replace_linear(dense,SpectralConfig(rank=8),rank_out=8)
        self.assertAlmostEqual(net.initial_projection_diagnostics["retained_energy_fraction"],1.,places=5)
        self.assertLess(net.initial_projection_diagnostics["padded_relative_frobenius_error"],.02)

    def test_end_to_end_drafter_training_and_freeze(self):
        import torch
        from experiments.qwen.qwen_v21_latent import make_model
        torch.manual_seed(23)
        net=spectralize(make_model(24,16,4,dim=16,zdim=4,layers=1),SpectralConfig())
        h=torch.randn(3,24); a=torch.randint(16,(3,)); y=torch.randint(17,(3,4))
        loss,_=net.train_loss(h,a,y,.01,1.)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(net.out.coefficients.grad)
        self.assertIsNotNone(net.context[1].coefficients.grad)
        net.eval()
        with torch.no_grad():
            ids,f,aux=net.propose_batch(h,a)
            probs=net.survival(f,aux)
            freeze_spectral(net)
            refresh_spectral(net)
            ids2,f2,aux2=net.propose_batch(h,a)
            probs2=net.survival(f2,aux2)
            self.assertEqual(tuple(ids2.shape),(3,4))
            self.assertTrue(torch.equal(ids,ids2))
            self.assertTrue(torch.allclose(probs,probs2,atol=1e-5,rtol=1e-5))


if __name__=="__main__":
    unittest.main()
