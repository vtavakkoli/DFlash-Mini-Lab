"""Structured adaptive selection, checkpoint basis persistence, launcher checks."""
import importlib.util
import unittest
from argparse import Namespace
from pathlib import Path
from experiments.qwen.qwen_v23_adaptive import choose_axes,select_basis,spectralize_adaptive,collect_input_power
from experiments.qwen.qwen_v23_spectral import SpectralConfig,dct_rows,replace_linear,make_spectral_linear
from experiments.qwen.run_qwen_v23_adaptive import Experiment,METHODS
from experiments.qwen.run_qwen_v23_adaptive_all import make_tasks
from experiments.qwen.run_qwen_v21 import summarize
from experiments.qwen.run_qwen_v20 import Config
import test_qwen_v21 as previous


class AdaptiveControls(unittest.TestCase):
    def test_select_axes_high_energy_and_ties(self):
        scores=[[0,0,0],[0,2,0],[0,0,10]]
        self.assertEqual(choose_axes(scores,1,1),([2],[2]))
        self.assertEqual(choose_axes([[1]*4 for _ in range(4)],2,2),([0,1],[0,1]))
        self.assertEqual(choose_axes(scores,1,3),([0,1,2],[2]))
        with self.assertRaises(ValueError):
            choose_axes(scores,4,1)

    def test_summary_names(self):
        simulator=previous.LatentTests()
        _,b=simulator.simulate("good",Config(width=1))
        _,s=simulator.simulate("good")
        row={"baseline":b,"v20":b,"baseline_correct":True}
        for m in METHODS:
            row[m]=s if m=="v23_3" else b
            row[m+"_exact"]=row[m+"_correct"]=True
        row["v20_exact"]=row["v20_correct"]=True
        summary=summarize([row],["v20",*METHODS],1,"generation")
        Experiment.add_summary(summary)
        self.assertTrue(summary["v23_3"]["eligible_for_spectral_speedup_claim"])
        self.assertGreater(summary["v23_3"]["speedup_vs_v23_0"],1)
        self.assertFalse(summary["v23_0"]["eligible_for_spectral_speedup_claim"])

    def test_launcher(self):
        a=Namespace(python="python",dtype="float32",denoise_steps=1,teacher_tokens=32768,
                   train_steps=1000,finetune_steps=2000,calibration_steps=300,
                   train_tokens=1024,latent_only=True,mode="full",
                   spectral_block=16,spectral_rank=8,spectral_bits=4,head_output_rank=0,
                   frequency_penalty=1.,prefix_decay=.7,block=4,batch_size=32,
                   activation_examples=1024,min_validation_examples=2000,
                   latent_samples=2,suites=["generation","fast"])
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual([x[0] for x in tasks],["v23_3-train","v23_3-generation","v23_3-fast","v23_3-latent-only-generation"])
        self.assertEqual(tasks[0][1][tasks[0][1].index("--min-validation-examples")+1],"2000")
        for _,cmd in tasks[1:]:
            self.assertIn("--reuse-checkpoint",cmd)
            self.assertEqual(cmd[cmd.index("--spectral-block")+1],"16")
            self.assertEqual(cmd[cmd.index("--spectral-bits")+1],"4")
            self.assertEqual(cmd[cmd.index("--checkpoint")+1],"logs/test/v23_3-latent.pt")


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class AdaptiveTorch(unittest.TestCase):
    def test_adaptive_high_frequency_and_basis_storage(self):
        import torch
        dense=torch.nn.Linear(8,8,bias=False)
        c=torch.tensor(dct_rows(8,8))
        with torch.no_grad():
            dense.weight.copy_(torch.outer(c[7],c[6]))
        cfg=SpectralConfig(rank=1)
        basis=select_basis(dense,cfg,1,"adaptive")
        self.assertEqual(basis[3]["input_frequencies"],[6])
        self.assertEqual(basis[3]["output_frequencies"],[7])
        net=replace_linear(dense,cfg,1,basis=basis,persist_basis=True,frozen=True)
        self.assertGreater(net.initial_projection_diagnostics["retained_energy_fraction"],.9999)
        self.assertIn("input_basis",net.state_dict())
        x=torch.randn(3,8)
        restored=make_spectral_linear(8,8,8,1,1,bias=False,frozen=True,persist_basis=True)
        restored.load_state_dict(net.state_dict())
        restored.refresh()
        self.assertTrue(torch.allclose(restored(x),net(x),atol=1e-6))
        self.assertTrue(torch.allclose(net(x),dense(x),atol=1e-5))

    def test_pca_and_activation_selection(self):
        import torch
        c=torch.tensor(dct_rows(8,8))
        dense=torch.nn.Linear(8,8,bias=False)
        with torch.no_grad():
            dense.weight.copy_(2*torch.outer(c[0],c[0])+torch.outer(c[7],c[7]))
        cfg=SpectralConfig(rank=1)
        plain=select_basis(dense,cfg,1,"adaptive")
        self.assertEqual(plain[3]["input_frequencies"],[0])
        power=torch.ones(1,8)
        power[0,7]=100
        aware=select_basis(dense,cfg,1,"activation",power)
        self.assertEqual(aware[3]["input_frequencies"],[7])
        pca=select_basis(dense,cfg,1,"pca")
        self.assertTrue(torch.allclose(pca[0]@pca[0].T,torch.eye(1),atol=1e-6))
        self.assertGreater(float((pca[0]@c[0]).abs()),.9999)

    def test_training_prefix_and_activation_hooks(self):
        import torch
        from experiments.qwen.qwen_v21_latent import make_model
        net=make_model(24,16,4,dim=16,zdim=4,layers=1,prefix_decay=.7)
        data=dict(h=torch.randn(8,24),a=torch.randint(16,(8,)),y=torch.randint(17,(8,4)))
        power=collect_input_power(net,data,torch.device("cpu"),8,4,8,23,1)
        self.assertEqual(tuple(power["context"].shape),(3,8))
        self.assertEqual(tuple(power["vocabulary"].shape),(2,8))
        net=spectralize_adaptive(net,SpectralConfig(), "activation",power)
        loss,_=net.train_loss(data["h"],data["a"],data["y"],.01,1.)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(net.out.coefficients.grad)


if __name__=="__main__":
    unittest.main()
