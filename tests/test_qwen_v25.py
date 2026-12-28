"""V25 regression checks. CUDA tests skip honestly on non-CUDA systems."""
import contextlib
import importlib.util
import unittest
from types import SimpleNamespace
from experiments.qwen.qwen_v25_corpus import splits,manifest,confirmation_cases,TOPICS,CONFIRM_TOPICS
from experiments.qwen.qwen_v25_verify import Dispatch
from experiments.qwen.run_qwen_v25 import parser,summarize
from experiments.qwen.qwen_v25_kernels import triton
from experiments.qwen.run_qwen_v25_all import tasks,add_args
import argparse
from pathlib import Path

HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

class TestCorpus(unittest.TestCase):
    def test_splits(self):
        a=splits(2501)
        sets=[set(q for q,_ in v) for v in a.values()]
        for i in range(len(sets)):
            for j in range(i):self.assertFalse(sets[i]&sets[j])
        self.assertEqual(len(TOPICS),len(set(TOPICS)))
        self.assertFalse(set(TOPICS)&set(CONFIRM_TOPICS))
        self.assertEqual(len(confirmation_cases()),50)
        self.assertFalse(set(q for _,q,_ in confirmation_cases())&set.union(*sets))
        self.assertEqual(manifest(2501),manifest(2501))
        self.assertNotEqual(manifest(2501)["sha256"],manifest(2502)["sha256"])

    def test_cli(self):
        a=parser().parse_args(["--train-only"])
        self.assertEqual(a.teacher_tokens,65536)
        self.assertEqual(a.checkpoint,"logs/v25-latent.pt")

    def test_launcher(self):
        p=argparse.ArgumentParser()
        add_args(p)
        a=p.parse_args([])
        for k,v in dict(mode="smoke",python="python",dtype="float32",teacher_tokens=2048,
                   train_steps=50,calibration_steps=25,reuse_trained_checkpoint=None,latent_only=True).items():
            setattr(a,k,v)
        jobs=tasks(a,Path("logs/test"))
        self.assertEqual(jobs[0][0],"v25-train")
        self.assertIn("profile-v25",[n for n,_ in jobs])
        self.assertNotIn("v25-confirmation",[n for n,_ in jobs])
        a.mode="full";a.stage="full"
        with self.assertRaises(ValueError):tasks(a,Path("logs/test"))
        a.reuse_trained_checkpoint="checkpoint.pt"
        self.assertIn("v25-confirmation",[n for n,_ in tasks(a,Path("logs/test"))])

class FakeGatedDeltaNet:
    def chunk_gated_delta_rule(self,*args,**kwargs):return "original"
    def recurrent_gated_delta_rule(self,*args,**kwargs):return "native"

class TestDispatch(unittest.TestCase):
    def test_scoped(self):
        module=FakeGatedDeltaNet()
        d=Dispatch(SimpleNamespace(modules=lambda:[module]),"native")
        key=SimpleNamespace(ndim=4,shape=(1,3,4,8))
        kwargs=dict(initial_state=object(),output_final_state=True)
        self.assertEqual(module.chunk_gated_delta_rule(None,key,None,**kwargs),"original")
        with d.enabled([3]):
            self.assertEqual(module.chunk_gated_delta_rule(None,key,None,**kwargs),"native")
            self.assertEqual(module.chunk_gated_delta_rule(None,key,None),"original")
            self.assertEqual(module.chunk_gated_delta_rule(None,key,None,cu_seqlens=object(),**kwargs),"original")
        self.assertEqual(d.hits,1)
        self.assertEqual(module.chunk_gated_delta_rule(None,key,None,**kwargs),"original")
        with self.assertRaises(RuntimeError):
            with d.enabled([3]):raise RuntimeError("test")
        self.assertEqual(module.chunk_gated_delta_rule(None,key,None,**kwargs),"original")

class TestClaims(unittest.TestCase):
    def row(self,i,rep,exact=True,direct=2,forced=0):
        def stats(seconds,accepted,source):
            return dict(seconds=seconds,tokens=32,accepted=accepted,proposed=accepted*2,
                target_calls=32-accepted,sources=source)
        return dict(question=str(i),confirmation_topic=str(i//5),repeat=rep,baseline_correct=True,
            baseline=stats(4,0,{}),v25_greedy=stats(3.9,0,{}),v25_greedy_exact=True,v25_greedy_correct=True,
            v25_causal=stats(1.7,4,{"direct":{"accepted":direct,"proposed":4,"forced_probes":forced}}),
            v25_causal_exact=exact,v25_causal_correct=True)
    def test_confirmation_gate(self):
        methods=["v25_greedy","v25_causal"]
        rows=[self.row(i,r) for i in range(50) for r in range(2)]
        self.assertTrue(summarize(rows,methods,100,"confirmation")["v25_causal"]["eligible_for_2x_confirmation"])
        self.assertFalse(summarize(rows[:-1],methods,100,"confirmation")["v25_causal"]["independent_confirmation_pass"])
        rows[0]=self.row(0,0,False)
        self.assertFalse(summarize(rows,methods,100,"confirmation")["v25_causal"]["eligible_for_speedup_claim"])
        rows=[self.row(i,r,direct=0) for i in range(50) for r in range(2)]
        self.assertFalse(summarize(rows,methods,100,"confirmation")["v25_causal"]["independent_confirmation_pass"])
        rows[0]=self.row(0,0,forced=1)
        self.assertFalse(summarize(rows,methods,100,"confirmation")["v25_causal"]["eligible_for_speedup_claim"])

@unittest.skipUnless(HAS_TORCH,"PyTorch unavailable")
class TestCausal(unittest.TestCase):
    def test_no_future_leakage_and_gradients(self):
        from experiments.qwen.qwen_v25_causal import make_causal,causal_loss
        torch.manual_seed(42)
        net=make_causal(12,9,4,dim=16)
        h=torch.randn(2,12);a=torch.tensor([1,2]);y=torch.tensor([[3,4,5,6],[1,2,3,4]])
        changed=y.clone();changed[:,2:]=0
        logits,_,_=net.rollout(h,a,y,1.)
        alt,_,_=net.rollout(h,a,changed,1.)
        self.assertTrue(torch.equal(logits[:,:3],alt[:,:3]))
        pred,features,aux=net.propose_batch(h,a)
        self.assertEqual(pred.shape,(2,4))
        survival=net.survival(features,aux)
        self.assertTrue(bool((survival[:,1:]<=survival[:,:-1]).all()))
        loss,*_=causal_loss(net,h,a,y,y.unsqueeze(-1),torch.ones(2,4,1)*.4,
                           torch.randn(2,4,12),2.,.5,.5,.5)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(net.cell.weight_hh.grad).all()))
        self.assertTrue(bool(torch.isfinite(net.hidden_head.weight.grad).all()))

@unittest.skipUnless(HAS_TORCH and triton is not None and torch.cuda.is_available(),"CUDA/Triton unavailable")
class TestCuda(unittest.TestCase):
    def test_recurrent_math(self):
        from experiments.qwen.qwen_v25_kernels import recurrent
        torch.manual_seed(4)
        q,k,v=[torch.randn(1,4,2,16,device="cuda") for _ in range(3)]
        g=-torch.rand(1,4,2,device="cuda");beta=torch.rand_like(g)
        initial=torch.randn(1,2,16,16,device="cuda")
        state=initial.clone();outputs=[]
        for i in range(4):
            ki=k[:,i];qi=q[:,i]/4
            state=state*g[:,i,:,None,None].exp()
            delta=(v[:,i]-(state*ki[...,None]).sum(-2))*beta[:,i,:,None]
            state=state+ki[...,None]*delta[...,None,:]
            outputs.append((state*qi[...,None]).sum(-2))
        actual,final=recurrent(q,k,v,g,beta,initial,True)
        self.assertTrue(torch.allclose(actual,torch.stack(outputs,1),rtol=3e-4,atol=3e-4))
        self.assertTrue(torch.allclose(final,state,rtol=3e-4,atol=3e-4))

    def test_packed_math(self):
        from experiments.qwen.qwen_v234_sparse import make_sparse_linear
        from experiments.qwen.qwen_v25_kernels import packed_layer
        layer=make_sparse_linear(19,23,8,4,4).cuda()
        layer.initialize(torch.randn(23,19,device="cuda"));layer.freeze()
        x=torch.randn(2,19,device="cuda")
        packed=packed_layer(layer)
        self.assertTrue(torch.allclose(layer(x),packed(x),rtol=2e-4,atol=2e-4))
        self.assertLess(packed.report()["runtime_weight_bytes"],layer.report()["runtime_weight_bytes"])

if __name__=="__main__":unittest.main()
