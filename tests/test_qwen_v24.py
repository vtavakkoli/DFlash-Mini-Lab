"""Pure transactional hybrid-cache simulations and optional PyTorch tests."""
import copy
import importlib.util
import math
import unittest
from experiments.qwen.qwen_v24_verify import (verify_round,profile,CostTable,modes,prefix_distribution,monotone_survival)
from experiments.qwen.qwen_v24_decode import RetrievalConfidence
from experiments.qwen.run_qwen_v24 import parser,check_args,summarize,confirmation_cases
from experiments.qwen.qwen_v21_latent import prompt_splits


class FakeHybrid:
    """A mutating attention history and non-invertible recurrent state."""
    @staticmethod
    def initial():
        return dict(kv=[2,4],recurrent=7)
    @staticmethod
    def next(cache):
        return (cache["recurrent"]+sum(cache["kv"][-2:]))%37
    @staticmethod
    def forward(tokens,cache,verify):
        predictions=[]
        for token in tokens:
            cache["kv"].append(token)
            cache["recurrent"]=(cache["recurrent"]*3+token*token)%41
            predictions.append(FakeHybrid.next(cache))
        return cache,predictions if verify else predictions[-1:],cache["recurrent"]
    @staticmethod
    def snapshot(cache):
        return copy.deepcopy(cache),0

    @classmethod
    def reference(cls,width):
        base=cls.initial(); cache=copy.deepcopy(base);truth=[cls.next(cache)];states=[copy.deepcopy(cache)]
        for _ in range(width):
            cache,p,_=cls.forward([truth[-1]],cache,False)
            truth.append(p[-1]);states.append(copy.deepcopy(cache))
        return base,truth,states


class VerificationTests(unittest.TestCase):
    def test_all_prefixes_and_modes(self):
        for width in range(2,13):
            base,truth,states=FakeHybrid.reference(width)
            for mode in modes(width):
                for accepted in range(width):
                    block=truth[:width]
                    if accepted<width-1:block[accepted+1]=(block[accepted+1]+1)%37
                    cache,good,nxt,hidden,m=verify_round(copy.deepcopy(base),block,
                        FakeHybrid.forward,FakeHybrid.snapshot,mode)
                    self.assertEqual(good,accepted+1,(width,mode,accepted))
                    self.assertEqual(cache,states[good])
                    self.assertEqual(nxt,truth[good])
                    self.assertEqual(hidden,states[good]["recurrent"])
                    self.assertLessEqual(m["replay_tokens"],good)
                    if mode=="anchor" and accepted==0:
                        self.assertEqual(m["replays"],0)
                        self.assertEqual(m["calls"],1)
                    if accepted==width-1:self.assertEqual(m["replays"],0)

    def test_late_partial_replay_reduced(self):
        base,truth,_=FakeHybrid.reference(8)
        block=truth[:8];block[6]=(block[6]+1)%37
        full=verify_round(copy.deepcopy(base),block,FakeHybrid.forward,FakeHybrid.snapshot,"full")[-1]
        chunk=verify_round(copy.deepcopy(base),block,FakeHybrid.forward,FakeHybrid.snapshot,"chunk4")[-1]
        self.assertEqual(full["replay_tokens"],6)
        self.assertEqual(chunk["replay_tokens"],2)

    def test_profile_preflight(self):
        base,truth,_=FakeHybrid.reference(8)
        r=profile(FakeHybrid.forward,FakeHybrid.snapshot,[(2,base,truth[0])],[2,4],1)
        self.assertTrue(all(x["exact"] for x in r["rounds"]))
        self.assertEqual(base,FakeHybrid.initial())
        def wrong(tokens,cache,verify):
            cache,p,h=FakeHybrid.forward(tokens,cache,verify)
            if verify:p[-1]=(p[-1]+1)%37
            return cache,p,h
        r=profile(wrong,FakeHybrid.snapshot,[(2,base,truth[0])],[2,4],1)
        t=CostTable(r)
        self.assertIn((4,"full"),t.disabled)
        self.assertTrue(math.isinf(t.cost(4,"full",2,3)))

    def test_cost_router(self):
        rows=[]
        for w in (2,4):
            for mode in modes(w):
                for k in range(w):
                    rows.append(dict(width=w,mode=mode,context=32,accepted=k,exact=True,
                                     p90_seconds=.015 if mode=="full" and k==w-1 else .06))
        t=CostTable(dict(rounds=rows))
        self.assertIsNone(t.choose([3,4,5],[.1,.01,0],32,.02,min_gain=1.05))
        proposal=t.choose([3,4,5],[.99,.99,.99],32,.02)
        self.assertEqual(proposal["mode"],"full")
        self.assertEqual(len(proposal["tokens"]),3)
        self.assertIsNone(t.choose([3,4,5],[.99,.99,.99],32,.02,query_cost=.08))
        self.assertEqual(monotone_survival([.7,.9,-1]),[.7,.7,0.])
        self.assertAlmostEqual(sum(prefix_distribution([.8,.4,.1])),1.)

    def test_retrieval_calibration_update(self):
        c=RetrievalConfidence({"local_strong":{"at_risk":[10,10,5],"prefix":[8,7,3]}},4)
        before=c.predict("local_strong",3)
        c.observe("local_strong",3,0)
        after=c.predict("local_strong",3)
        self.assertTrue(all(a<=b for a,b in zip(after,before)))
        self.assertEqual(c.predict("ngram",3),[0,0,0])


class EvaluationTests(unittest.TestCase):
    def test_confirmation_disjoint(self):
        q={x[1] for x in confirmation_cases()}
        self.assertEqual(len(q),50)
        teacher={x[0] for rows in prompt_splits(2021).values() for x in rows}
        self.assertFalse(q&teacher)

    def test_claim_requires_optimized_greedy_and_exactness(self):
        row=dict(question="test",baseline_correct=True,v24_greedy_correct=True,v24_sparse_correct=True,
                 v24_greedy_exact=True,v24_sparse_exact=True)
        for k,seconds,n in (("baseline",2,0),("v24_greedy",1,0),("v24_sparse",1.3,1)):
            row[k]=dict(seconds=seconds,tokens=10,target_calls=10,accepted=n,proposed=n,sources={})
        s=summarize([row],["v24_greedy","v24_sparse"],1,"fast")
        self.assertGreater(s["v24_sparse"]["speedup"],1)
        self.assertFalse(s["v24_sparse"]["eligible_for_speedup_claim"])
        row["v24_sparse"]["seconds"]=.7
        self.assertTrue(summarize([row],["v24_greedy","v24_sparse"],1,"fast")["v24_sparse"]["eligible_for_speedup_claim"])
        row["v24_sparse_exact"]=False
        self.assertFalse(summarize([row],["v24_greedy","v24_sparse"],1,"fast")["v24_sparse"]["eligible_for_speedup_claim"])

    def test_confirmation_needs_complete_repeated_prompt_set(self):
        rows=[]
        for i,(_,q,_) in enumerate(confirmation_cases()):
            for rep in range(2):
                r=dict(question=q,confirmation_topic=i//5,baseline_correct=None,
                       v24_greedy_correct=None,v24_sparse_correct=None,v24_greedy_exact=True,v24_sparse_exact=True)
                for k,t,n in (("baseline",3,0),("v24_greedy",2,0),("v24_sparse",.9,1)):
                    r[k]=dict(seconds=t,tokens=15,target_calls=10,accepted=n,proposed=n,sources={})
                rows.append(r)
        s=summarize(rows,["v24_greedy","v24_sparse"],100,"confirmation")["v24_sparse"]
        self.assertTrue(s["eligible_for_2x_confirmation"])
        self.assertEqual(s["paired_95pct_interval_vs_optimized_greedy"]["clusters"],10)
        self.assertFalse(summarize(rows[:-1],["v24_greedy","v24_sparse"],100,"confirmation")["v24_sparse"]["independent_confirmation_pass"])

    def test_args(self):
        p=parser();a=p.parse_args([]);check_args(p,a)
        with self.assertRaises(SystemExit):
            check_args(p,p.parse_args(["--width","1"]))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class DirectTorchTests(unittest.TestCase):
    def test_coarse_kd(self):
        import torch
        from experiments.qwen.qwen_v24_direct import coarse_kd
        logits=torch.log(torch.tensor([[[.4,.3,.2,.1]]])).requires_grad_()
        ids=torch.tensor([[[0,2,-1]]]);probs=torch.tensor([[[.4,.2,.2]]])
        kd=coarse_kd(logits,ids,probs,1.)
        self.assertAlmostEqual(float(kd),-(.4*math.log(.4)+.2*math.log(.2)+.4*math.log(.4)),places=5)
        kd.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())
    def test_direct_and_sparse(self):
        import torch
        from experiments.qwen.qwen_v24_direct import make_direct,loss
        from experiments.qwen.qwen_v234_sparse import spectralize_sparse
        from experiments.qwen.qwen_v23_spectral import SpectralConfig
        dense=make_direct(16,12,4,dim=16)
        sparse=spectralize_sparse(copy.deepcopy(dense),SpectralConfig(),backend="coo")
        h=torch.randn(3,16);a=torch.randint(13,(3,));y=torch.randint(13,(3,4))
        si=torch.tensor([0,2,-1]).expand(3,4,3);sp=torch.tensor([.5,.1,.2]).expand(3,4,3)
        for m in (dense,sparse):
            l,ce,kd=loss(m,h,a,y,si,sp,2.,.5)
            self.assertTrue(torch.isfinite(l).item())
            l.backward()
            ids,f,aux=m.propose_batch(h,a)
            self.assertEqual(ids.shape,(3,4))
            self.assertTrue((m.survival(f,aux)[:,1:]<=m.survival(f,aux)[:,:-1]).all().item())
        sparse.context[1].freeze();sparse.out.freeze()
        self.assertEqual(sparse.propose_batch(h,a)[0].shape,(3,4))
        self.assertGreater(sparse.out.report()["runtime_nnz"],0)


if __name__=="__main__":unittest.main()
