"""Pure policy, claim and corpus regression tests; optional actual tensor/CUDA tests."""
import argparse
import importlib.util
import unittest
from pathlib import Path
from experiments.qwen.qwen_v26_corpus import splits,manifest,confirmation_cases,CONFIRM_TOPICS
from experiments.qwen.qwen_v26_checkpoint import accepted_count,PrefixCostTable
from experiments.qwen.qwen_v26_decode import choose_horizon
from experiments.qwen.run_qwen_v26 import parser,check_v26_args,summarize
from experiments.qwen.run_qwen_v26_all import add_args,tasks
from experiments.qwen.qwen_v25_kernels import triton

HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:import torch

class TestCorpus(unittest.TestCase):
    def test_splits(self):
        data=splits(2601)
        self.assertGreater(sum(map(len,data.values())),4000)
        s=[set(q for q,_ in v) for v in data.values()]
        self.assertEqual(len(set.union(*s)),sum(map(len,s)))
        self.assertFalse(set(q for _,q,_ in confirmation_cases())&set.union(*s))
        self.assertEqual(len(confirmation_cases()),50)
        self.assertEqual(len(CONFIRM_TOPICS),10)
        self.assertEqual(manifest(2601),manifest(2601))
        self.assertNotEqual(manifest(2601)["sha256"],manifest(2602)["sha256"])
    def test_cli(self):
        p=parser();a=p.parse_args([]);check_v26_args(p,a)
        self.assertEqual(a.teacher_tokens,131072)
        self.assertEqual(a.checkpoint_max_width,9)
    def test_launcher(self):
        p=argparse.ArgumentParser();add_args(p);a=p.parse_args([])
        for k,v in dict(mode="smoke",python="python",dtype="float32",teacher_tokens=2048,train_steps=50,
                         calibration_steps=25,reuse_trained_checkpoint=None,latent_only=True).items():setattr(a,k,v)
        jobs=tasks(a,Path("logs/test"))
        self.assertEqual(jobs[0][0],"v26-train")
        self.assertIn("v26-ablation-generation",[n for n,_ in jobs])
        self.assertNotIn("v26-confirmation",[n for n,_ in jobs])
        a.mode="full";a.stage="full"
        with self.assertRaises(ValueError):tasks(a,Path("logs/test"))
        a.reuse_trained_checkpoint="checkpoint.pt"
        self.assertIn("v26-latent-only-confirmation",[n for n,_ in tasks(a,Path("logs/test"))])

class TestPolicy(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(accepted_count([4,5,6],[5,6,7]),3)
        self.assertEqual(accepted_count([4,5,0],[5,6,7]),2)
        self.assertEqual(accepted_count([4,0,6],[5,6,7]),1)
        with self.assertRaises(ValueError):accepted_count([1,2],[3])
    def table(self):
        rows=[]
        for w in (2,3,5):
            for k in range(w):
                rows.append(dict(context=64,width=w,mode="full",accepted=k,exact=True,p90_seconds=.035))
                for seed in (1,2):
                    rows.append(dict(context=64,width=w,mode="checkpoint",accepted=k,exact=True,
                        p90_seconds=.017+seed*.001))
        return dict(rounds=rows,greedy=[dict(context=64,median_seconds=.02)])
    def test_checkpoint_route(self):
        report=self.table();table=PrefixCostTable(report)
        self.assertAlmostEqual(table.cost(3,"checkpoint",0,64),.019)
        result=table.choose([1,2,3,4],[.9,.8,.7,.6],64,.02,.001)
        self.assertEqual(result["mode"],"checkpoint")
        report["rounds"].append(dict(context=64,width=5,mode="checkpoint",accepted=0,exact=False,p90_seconds=None))
        table=PrefixCostTable(report)
        self.assertEqual(table.checkpoint_disabled,[5])
        self.assertEqual(table.cost(5,"checkpoint",4,64),float("inf"))
        self.assertEqual(PrefixCostTable(report,False).cost(3,"checkpoint",0,64),float("inf"))
    def test_bypass_adaptive(self):
        table=PrefixCostTable(self.table())
        class R:
            details={str(k):{"candidates":{"eager":{"p90_ms":1.}}} for k in (1,2,4)}
            def available(self,cap):return [k for k in (1,2,4) if k<=cap]
            def cost(self,k):return .001
        r=R()
        self.assertIsNone(choose_horizon(r,table,4,[0]*4,64,.02,.003,1.05)[0])
        self.assertEqual(choose_horizon(r,table,4,[0]*4,64,.02,.003,1.05,bypass=False)[0],1)
        self.assertEqual(choose_horizon(r,table,4,[.9,.8,.7,.6],64,.02,.001,1.05)[0],4)
        self.assertIsNone(choose_horizon(r,table,0,[.9],64,.02,.001,1.05)[0])

class TestClaims(unittest.TestCase):
    def test_confirmation(self):
        def row(i,r,exact=True,accepted=2,diagnostic=False):
            def m(sec,n):return dict(seconds=sec,tokens=32,accepted=n,proposed=2*n,
                target_calls=32-n,sources={"direct":{"accepted":n,"proposed":2*n}},
                timing_mode="synchronized_diagnostic" if diagnostic else "wall_boundaries")
            return dict(question=str(i),confirmation_topic=str(i//5),repeat=r,baseline_correct=True,
                baseline=m(4,0),v26_greedy=m(3.9,0),v26_adaptive=m(1.7,accepted),
                v26_greedy_exact=True,v26_greedy_correct=True,v26_adaptive_exact=exact,v26_adaptive_correct=True)
        methods=["v26_greedy","v26_adaptive"]
        rows=[row(i,r) for i in range(50) for r in range(2)]
        self.assertTrue(summarize(rows,methods,100,"confirmation")["v26_adaptive"]["eligible_for_2x_confirmation"])
        self.assertFalse(summarize(rows[:-1],methods,100,"confirmation")["v26_adaptive"]["independent_confirmation_pass"])
        rows[0]=row(0,0,False)
        self.assertFalse(summarize(rows,methods,100,"confirmation")["v26_adaptive"]["eligible_for_speedup_claim"])
        rows[0]=row(0,0,diagnostic=True)
        self.assertFalse(summarize(rows,methods,100,"confirmation")["v26_adaptive"]["eligible_for_speedup_claim"])

@unittest.skipUnless(HAS_TORCH,"PyTorch unavailable")
class TestPrefixTraining(unittest.TestCase):
    def test_risk_mask(self):
        from experiments.qwen.qwen_v26_causal import at_risk_mask
        pred=torch.tensor([[1,2,0,4],[5,2,3,4]])
        y=torch.tensor([[1,2,3,4],[5,2,3,4]])
        risk,prefix,same=at_risk_mask(pred,y,5)
        self.assertEqual(risk.tolist(),[[True,True,True,False],[True,False,False,False]])
        self.assertEqual(prefix.tolist(),[[True,True,False,False],[False,False,False,False]])
    def test_loss_and_teacher_shared(self):
        from experiments.qwen.qwen_v26_causal import make_prefix,prefix_loss
        torch.manual_seed(26)
        teacher=torch.randn(9,12);net=make_prefix(12,9,4,dim=16,teacher=(teacher,None))
        h=torch.randn(3,12);a=torch.tensor([1,2,3]);y=torch.randint(0,10,(3,4))
        si=y.clamp_max(8).unsqueeze(-1);sp=torch.ones_like(si,dtype=torch.float32)*.4
        loss,m=prefix_loss(net,h,a,y,si,sp,torch.randn(3,4,12),2.,.5,.5)
        loss.backward();self.assertTrue(torch.isfinite(net.cell.weight_hh.grad).all())
        self.assertTrue(torch.isfinite(net.hidden_head.weight.grad).all())
        self.assertIsNone(net.teacher_weight.grad)
        self.assertNotIn("teacher_weight",net.state_dict())
        ids,f,u=net.propose_batch(h,a,steps=1) # generic validator passes legacy steps=1
        self.assertEqual(ids.shape,(3,4))
        short,_,_=net.propose_batch(h,a,horizon=2)
        self.assertTrue(torch.equal(ids[:,:2],short))
        self.assertTrue((net.gate_survival(h,a)[:,1:]<=net.gate_survival(h,a)[:,:-1]).all())

@unittest.skipUnless(HAS_TORCH and triton is not None and torch.cuda.is_available(),"CUDA/Triton unavailable")
class TestCuda(unittest.TestCase):
    def test_checkpoints(self):
        from experiments.qwen.qwen_v26_checkpoint import checkpoints
        torch.manual_seed(26)
        q,k,v=[torch.randn(1,4,2,16,device="cuda") for _ in range(3)]
        g=-torch.rand(1,4,2,device="cuda");beta=torch.rand_like(g);initial=torch.randn(1,2,16,16,device="cuda")
        state=initial.clone();out=[];states=[]
        for i in range(4):
            ki=k[:,i];qi=q[:,i]/4
            state=state*g[:,i,:,None,None].exp()
            delta=(v[:,i]-(state*ki[...,None]).sum(-2))*beta[:,i,:,None]
            state=state+ki[...,None]*delta[...,None,:];states.append(state.clone())
            out.append((state*qi[...,None]).sum(-2))
        actual,record=checkpoints(q,k,v,g,beta,initial,True)
        self.assertTrue(torch.allclose(actual,torch.stack(out,1),rtol=3e-4,atol=3e-4))
        self.assertTrue(torch.allclose(record,torch.stack(states),rtol=3e-4,atol=3e-4))
    def test_fusion_graph(self):
        from experiments.qwen.qwen_v26_causal import make_prefix
        from experiments.qwen.qwen_v26_inference import Fused,Graph,eager
        torch.manual_seed(26)
        net=make_prefix(12,17,4,dim=16).cuda().eval()
        h=torch.randn(1,12,device="cuda");a=torch.tensor([1],device="cuda")
        with torch.inference_mode():
            fn=Fused(net);ids,s=eager(net,h,a,4);ids2,s2=fn(h,a,4)
            self.assertTrue(torch.equal(ids,ids2))
            self.assertTrue(torch.allclose(s,s2,rtol=2e-3,atol=2e-4))
            graph=Graph(fn,h,a,4)
            for x in (h,h+1):
                ids,s=eager(net,x,a,4);ids2,s2=graph(x,a,4)
                self.assertTrue(torch.equal(ids,ids2))
                self.assertTrue(torch.allclose(s,s2,rtol=2e-3,atol=2e-4))

if __name__=="__main__":unittest.main()
