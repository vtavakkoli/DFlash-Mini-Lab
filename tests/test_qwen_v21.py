"""CPU controls and optional PyTorch model smoke tests."""
import importlib.util
import unittest

from experiments.qwen.qwen_v21_latent import (LatentProducer, Proposal, aligned_windows, best_prefix,
                             make_model, prefix_length, prompt_splits, shortlist)
from experiments.qwen.run_qwen_v20 import Config, RoundGate, decode_tokens
from experiments.qwen.run_qwen_v21 import summarize
from test_qwen_v19 import Clock, Model, EmptyDrafter
import copy


class LatentTests(unittest.TestCase):
    def test_teacher_alignment_and_splits(self):
        self.assertEqual(aligned_windows([10,11,12,13,14],2,2),
                         [(0,10,[11,12]),(2,12,[13,14])])
        self.assertEqual(aligned_windows([1,2],2),[])
        splits=prompt_splits(2021)
        sets=[set(v) for v in splits.values()]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        self.assertEqual(splits,prompt_splits(2021))
        self.assertEqual(prefix_length([1,2,9,4],[1,2,3,4]),2)
        self.assertEqual(shortlist([[1,2,1],[1,3]],[1],2),[1,2])

    def test_risk_penalty_and_prefix_selection(self):
        p=best_prefix([1,2,3,4],[.9,.8,.7,.6],2,4,.1,risk_weight=0.)
        q=best_prefix([1,2,3,4],[.9,.8,.7,.6],2,4,.1,risk_weight=.5)
        self.assertGreaterEqual(p.predicted_gain,q.predicted_gain)
        self.assertGreaterEqual(len(p.tokens),2)
        self.assertEqual(best_prefix([1],[1.],2,4,.1).tokens,[])
        p=best_prefix([1,2,3,4],[.9,.95,.8,.6],2,4,.1)
        self.assertTrue(all(x>=y for x,y in zip(p.survival,p.survival[1:])))

    def test_oov_eos_and_cold_probe(self):
        c=Clock()
        g=RoundGate(Config())
        pr=LatentProducer(lambda _: [([1,2,None,3],[1.,1.,1.,1.])],8,c,min_gain=1.)
        self.assertEqual(pr.propose(1,8,1.,g,0,set(),3).tokens,[])
        pr=LatentProducer(lambda _: [([1,2,3,4],[.01]*4)],8,c,min_gain=2.,explore=1)
        p=pr.propose(1,8,1.,g,0,set(),3)
        self.assertTrue(p.forced)
        self.assertEqual(len(p.tokens),3)
        pr.selected()
        self.assertEqual(pr.propose(1,8,1.,g,10,set(),3).tokens,[])
        pr=LatentProducer(lambda _: [([1,2,3,4],[1.]*4)],8,c,min_gain=1.)
        self.assertEqual(pr.propose(1,8,1.,g,0,{3},3).tokens,[1,2,3])

    def simulate(self,kind,config=None,limit=96,eos=()):
        clock=Clock(); model=Model(clock,periodic=True)
        def snapshot(cache):
            clock.now+=.10
            return copy.deepcopy(cache),0
        def predict(nxt):
            clock.now+=.15
            future=[(nxt+j)%8+1 for j in range(8)]
            if kind=="good":
                return [(future,[1.]*8)]
            if kind=="bad":
                return [([999]*8,[1.]*8)]
            return [([None]*8,[0.]*8)]
        neural=LatentProducer(predict,8,clock,query_interval=4,
                              min_gain=1.05,explore=1)
        return decode_tokens([1,2,3,4],limit,set(eos),None,
            config or Config(),model,snapshot,clock,neural)

    def test_target_agreement_and_latent_telemetry(self):
        base,bm=self.simulate("good",Config(width=1))
        out,m=self.simulate("good")
        self.assertEqual(out,base)
        self.assertGreater(m["sources"]["latent"]["accepted"],0)
        self.assertLess(m["target_calls"],bm["target_calls"])
        self.assertGreater(bm["seconds"]/m["seconds"],1.)
        self.assertAlmostEqual(m["budget"]["ledger_residual"],0.)

    def test_rejected_latent_trial_replayed(self):
        base,bm=self.simulate("good",Config(width=1))
        out,m=self.simulate("bad")
        self.assertEqual(out,base)
        self.assertEqual(m["accepted"],0)
        self.assertGreater(m["sources"]["latent"]["replays"],0)
        self.assertEqual(m["target_calls"],bm["target_calls"]+m["sources"]["latent"]["replays"])

    def test_query_only_cost_is_debited(self):
        base,bm=self.simulate("good",Config(width=1))
        out,m=self.simulate("none")
        self.assertEqual(out,base)
        self.assertEqual(m["target_calls"],bm["target_calls"])
        self.assertGreater(m["sources"]["latent"]["query_only"],0)
        self.assertGreater(m["budget"]["gross_loss"],0.)
        self.assertAlmostEqual(m["budget"]["ledger_residual"],0.)

    def test_no_budget_no_latent_queries(self):
        _,m=self.simulate("good",Config(initial_budget=0.,refill=0.))
        self.assertEqual(m["sources"]["latent"]["queries"],0)
        self.assertEqual(m["accepted"],0)

    def test_summary_separates_latent_from_retrieval(self):
        _,base=self.simulate("good",Config(width=1))
        _,spec=self.simulate("good")
        row=dict(baseline=base,v20=base,v21=spec,v20_exact=True,v21_exact=True,
                 baseline_correct=True,v20_correct=True,v21_correct=True)
        # A V20 row uses the V20 metrics (no latent key required).
        s=summarize([row],["v20","v21"],1,"fast")
        self.assertGreater(s["v21"]["latent_accepted"],0)
        self.assertTrue(s["v21"]["eligible_for_latent_speedup_claim"])
        self.assertFalse(summarize([row],["v20","v21"],2,"fast")["v21"]["eligible_for_latent_speedup_claim"])
        self.assertFalse(summarize([row],["v21"],1,"fast")["v21"]["eligible_for_latent_speedup_claim"])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable")
class TorchTests(unittest.TestCase):
    def test_model_training_and_inference(self):
        import torch
        torch.manual_seed(21)
        model=make_model(24,16,4,dim=16,zdim=4,layers=1)
        h=torch.randn(3,24); a=torch.randint(16,(3,)); y=torch.randint(17,(3,4))
        loss,parts=model.train_loss(h,a,y,.01,1.)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(model.prior.weight.grad)
        self.assertIsNotNone(model.posterior[0].weight.grad)
        model.eval()
        with torch.no_grad():
            ids,features,aux=model.propose_batch(h,a,sample=True,mean_first=True)
            probs=model.survival(features,aux)
            mean,_,_=model.propose_batch(h,a)
            ids2,f2,x2=model.propose_batch(h,a,steps=2)
            p2=model.survival(f2,x2)
            self.assertEqual(tuple(ids2.shape),(3,4))
            self.assertTrue((p2[:,1:]<=p2[:,:-1]).all().item())
        self.assertEqual(tuple(ids.shape),(3,4))
        self.assertTrue((probs[:,1:]<=probs[:,:-1]).all().item())
        self.assertTrue(torch.equal(ids[0],mean[0]))
        self.assertTrue((probs>=0).all().item())
        self.assertTrue((probs<=1).all().item())
        model2=make_model(24,16,4,dim=16,zdim=4,layers=1,deterministic=True)
        loss,_=model2.train_loss(h,a,y,.01,1.)
        self.assertTrue(torch.isfinite(loss).item())


if __name__=="__main__":
    unittest.main()
