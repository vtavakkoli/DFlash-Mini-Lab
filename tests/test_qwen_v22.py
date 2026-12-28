"""CeNN architecture, matched-control, and scheduling checks."""
import importlib.util
import unittest
from argparse import Namespace
from pathlib import Path

from experiments.qwen.qwen_v22_cenn import validate_cenn, contraction_bound, make_cenn_model, make_cellular_denoiser
from experiments.qwen.run_qwen_v22 import Experiment
from experiments.qwen.run_qwen_v22_all import make_tasks
from experiments.qwen.run_qwen_v21 import summarize
from experiments.qwen.run_qwen_v20 import Config
import test_qwen_v21 as previous


class CeNNControls(unittest.TestCase):
    def test_constraints(self):
        validate_cenn(128,8,3,.8,.9)
        self.assertAlmostEqual(contraction_bound(.8,.9),.92)
        for args in [(128,3,3,.8,.9),(128,8,0,.8,.9),(128,8,3,0,.9),
                     (128,8,3,1.1,.9),(128,8,3,.8,1.),(128,8,3,.8,float("nan"))]:
            with self.assertRaises(ValueError):
                validate_cenn(*args)

    def test_matched_comparison_summary(self):
        simulator=previous.LatentTests()
        _,b=simulator.simulate("good",Config(width=1))
        _,s=simulator.simulate("good")
        row={"baseline":b,"v20":b,"v21":b,"v22":s,
             "baseline_correct":True}
        # In a real V21 result, even a non-proposing neural path reports
        # empty latent-source telemetry, as simulated by the width-one path.
        for m in ("v20","v21","v22"):
            row[m+"_exact"]=True
            row[m+"_correct"]=True
        summary=summarize([row],["v20","v21","v22"],1,"generation")
        Experiment.add_summary(summary)
        self.assertGreater(summary["v22"]["speedup_vs_v21"],1)
        self.assertTrue(summary["v22"]["eligible_for_cenn_speedup_claim"])
        row["v21_exact"]=False
        summary=summarize([row],["v20","v21","v22"],1,"generation")
        Experiment.add_summary(summary)
        self.assertFalse(summary["v22"]["eligible_for_cenn_speedup_claim"])
        self.assertEqual(Experiment.network_key("v21"),"transformer")

    def test_launcher_full_and_smoke(self):
        a=Namespace(python="python",dtype="float32",train_tokens=1024,teacher_tokens=16384,
                    train_steps=400,calibration_steps=120,mode="full",denoise_steps=1,latent_only=True)
        tasks=make_tasks(a,Path("logs/test"))
        self.assertEqual(len(tasks),6)
        self.assertEqual(tasks[0][0],"v22-train")
        self.assertIn("--train-transformer-control",tasks[0][1])
        self.assertIn("--train-deterministic",tasks[0][1])
        for _,cmd in tasks[1:]:
            self.assertIn("--reuse-checkpoint",cmd)
            self.assertIn("--compare-transformer-control",cmd)
            self.assertIn("--compare-deterministic",cmd)
            self.assertIn("--compare-v19",cmd)
            self.assertEqual(cmd[cmd.index("--checkpoint")+1],"logs/test/v22-latent.pt")
        self.assertIn("--source",tasks[-1][1])
        a.mode="smoke"
        for _,cmd in make_tasks(a,Path("logs/test"))[1:]:
            self.assertEqual(cmd[cmd.index("--limit")+1],"2")
            self.assertEqual(cmd[cmd.index("--tokens")+1],"64")


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class CeNNTorch(unittest.TestCase):
    def test_dynamics_bound_and_locality(self):
        import torch
        torch.manual_seed(22)
        net=make_cellular_denoiser(8,groups=2,steps=1,dt=.8,rho=.9)
        with torch.no_grad():
            net.feedback.mul_(100)
            self.assertLessEqual(float(net.bounded_feedback().abs().sum((1,2)).max()),.90001)
            u=torch.randn(2,8,7)
            x=torch.randn_like(u); x2=x+.2*torch.randn_like(x)
            next1=net.evolve(u,x); next2=net.evolve(u,x2)
            observed=float((next1-next2).abs().max())
            expected=contraction_bound(.8,.9)*float((x-x2).abs().max())
            self.assertLessEqual(observed,expected+1e-5)
            changed=x.clone(); changed[:,:,0]+=.5
            out=net.evolve(u,changed)
            self.assertTrue(torch.equal(next1[:,:,2:],out[:,:,2:]))
            self.assertEqual(tuple(net(u.transpose(1,2)).shape),(2,7,8))

    def test_drafter_training_and_proposal(self):
        import torch
        torch.manual_seed(22)
        for deterministic in (False,True):
            model=make_cenn_model(24,16,4,dim=16,zdim=4,deterministic=deterministic,cenn_groups=4)
            h=torch.randn(3,24); a=torch.randint(16,(3,)); y=torch.randint(17,(3,4))
            loss,_=model.train_loss(h,a,y,.01,1.)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            for p in (model.denoiser.feedback,model.denoiser.control.weight):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all().item())
            if not deterministic:
                self.assertIsNotNone(model.prior.weight.grad)
                self.assertIsNotNone(model.posterior[0].weight.grad)
            with torch.no_grad():
                for steps in (1,2):
                    ids,f,aux=model.propose_batch(h,a,sample=True,mean_first=True,steps=steps)
                    probs=model.survival(f,aux)
                    self.assertEqual(tuple(ids.shape),(3,4))
                    self.assertTrue((probs[:,1:]<=probs[:,:-1]).all().item())
                    self.assertTrue((probs>=0).all().item())
                    self.assertTrue((probs<=1).all().item())


if __name__=="__main__":
    unittest.main()
