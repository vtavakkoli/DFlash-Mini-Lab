"""Pure CPU tests for V20 controller, budget, cache isolation and report audit."""
import copy
import unittest

from experiments.qwen.run_qwen_v20 import (Budget, Candidate, Config, EvidenceIndex, RoundGate,
                          Snapshotter, append_only_update, decode_tokens,
                          summarize, wilson_lower)
from test_qwen_v19 import Clock, Model, BadDrafter, EmptyDrafter, PartialDrafter


def simulate(config, drafter, limit=200, eos=(), periodic=False, prompt=(1,2,3,4)):
    clock=Clock()
    model=Model(clock,periodic)

    def snapshot(cache):
        clock.now+=.1
        return copy.deepcopy(cache),0

    return decode_tokens(prompt,limit,set(eos),drafter,config,model,snapshot,clock)


class ControllerTests(unittest.TestCase):
    def test_wilson_monotone(self):
        self.assertEqual(wilson_lower(0,0,1.28),0)
        self.assertEqual(wilson_lower(0,10,1.28),0)
        self.assertGreater(wilson_lower(3,3,1.28),wilson_lower(1,1,1.28))
        self.assertLess(wilson_lower(8,10,1.28),.8)

    def test_uncertain_width_limited_then_grows(self):
        g=RoundGate(Config(width=128))
        self.assertFalse(g.certified)
        self.assertEqual(g.allowed(),7)
        g.observe(7,7,2.,1.,8)
        self.assertFalse(g.certified)
        self.assertEqual(g.allowed(),14)
        g.observe(14,14,2.,1.,23)
        self.assertEqual(g.allowed(),15)
        self.assertFalse(g.certified)
        g.observe(15,15,2.,1.,39)
        self.assertTrue(g.certified)
        self.assertEqual(g.allowed(),30)
        g.observe(30,30,3.,1.,70)
        self.assertEqual(g.allowed(),60)

    def test_cooldown_and_history(self):
        g=RoundGate(Config())
        for pos,wait in [(5,8),(20,16),(40,32)]:
            self.assertFalse(g.observe(7,0,4.,1.,pos))
            self.assertFalse(g.ready(pos+wait-1))
            self.assertTrue(g.ready(pos+wait))
        self.assertEqual(g.strikes,3)
        g.observe(7,7,2.,1.,80)
        self.assertEqual(g.strikes,0)
        self.assertTrue(g.ready(80))

    def test_budget_debt_and_recovery(self):
        b=Budget(Config(initial_budget=3.,refill=.5,max_budget=10.))
        self.assertTrue(b.allows(3.))
        self.assertEqual(b.settle(1,6.,1.,3.),-5.)
        self.assertEqual(b.balance,-2.)
        self.assertEqual(b.max_debt,2.)
        self.assertEqual(b.overruns,1)
        self.assertFalse(b.allows(0.))
        for _ in range(10):
            b.greedy()
        self.assertTrue(b.allows(3.))
        b.settle(20,1.,1.,3.)
        self.assertEqual(b.balance,10.)
        self.assertEqual(b.gross_loss,5.)
        self.assertEqual(b.gross_gain,19.)
        self.assertAlmostEqual(b.report()["ledger_residual"],0.)

    def test_no_credit_no_probe(self):
        base,bm=simulate(Config(width=1),None)
        out,m=simulate(Config(source="ngram",initial_budget=0.,refill=0.),BadDrafter())
        self.assertEqual(base,out)
        self.assertEqual(m["target_calls"],bm["target_calls"])
        self.assertEqual(m["proposed"],0)
        self.assertEqual(m["sources"]["ngram"]["queries"],0)
        self.assertGreater(m["budget_steps"],100)

    def test_affordable_shrinks_probe_and_ablation(self):
        c=Config(initial_budget=2.2,max_budget=10.)
        g=RoundGate(c)
        b=Budget(c)
        cap=g.affordable(100,b)
        self.assertGreaterEqual(cap,c.min_draft)
        self.assertLess(cap,g.allowed())
        self.assertTrue(b.allows(g.reserve(cap)))
        self.assertFalse(b.allows(g.reserve(cap+1)))
        ablated=Budget(Config(initial_budget=0.,refill=0.,budget_gate=False))
        self.assertTrue(ablated.allows(100.))
        g=RoundGate(Config(confidence_gate=False))
        g.observe(7,7,2.,1.,8)
        g.observe(14,14,2.,1.,23)
        self.assertFalse(g.certified)
        self.assertEqual(g.allowed(),28)

    def test_invalid_config(self):
        for kwargs in ({"refill":-1.},{"min_match":3},{"initial_budget":100.},
                       {"confidence_z":float("inf")},{"min_observations":13}):
            with self.assertRaises(ValueError):
                Config(**kwargs)

    def test_evidence(self):
        c=Config()
        self.assertFalse(Candidate([1,2,3],4,1,1).plausible(c))
        self.assertFalse(Candidate([1,2,3],9,1,4).plausible(c))
        self.assertTrue(Candidate([1,2,3],9,2,3).strong(c))
        self.assertTrue(Candidate([1,2,3],8,1,1).plausible(c))
        self.assertFalse(Candidate([1,2,3],8,1,1).strong(c))
        idx=EvidenceIndex(list(range(1,9))*8+[1,2])
        cand=idx.evidence(3,30,c.min_match,c.min_draft)
        self.assertTrue(cand.strong(c))
        self.assertEqual(cand.tokens,([4,5,6,7,8,1,2,3]*4)[:30])


class DecodeTests(unittest.TestCase):
    def test_bad_drafts_bounded_and_exact(self):
        base,bm=simulate(Config(width=1),None)
        out,m=simulate(Config(source="ngram"),BadDrafter())
        self.assertEqual(out,base)
        self.assertEqual(m["accepted"],0)
        self.assertLessEqual(m["sources"]["ngram"]["blocks"],3)
        self.assertEqual(m["target_calls"],bm["target_calls"]+m["sources"]["ngram"]["replays"])
        self.assertGreater(m["budget_steps"],0)

    def test_partial_rejection_exact(self):
        base,_=simulate(Config(width=1),None,periodic=True)
        out,m=simulate(Config(source="ngram"),PartialDrafter(),periodic=True)
        self.assertEqual(out,base)
        self.assertGreater(m["accepted"],0)
        self.assertGreater(m["sources"]["ngram"]["replays"],0)

    def test_periodic_wide_and_exact(self):
        base,bm=simulate(Config(width=1),None,limit=512,periodic=True)
        out,m=simulate(Config(),EmptyDrafter(),limit=512,periodic=True)
        self.assertEqual(base,out)
        self.assertGreater(m["accepted"],400)
        self.assertGreaterEqual(m["sources"]["local"]["max_draft"],64)
        self.assertGreater(m["sources"]["local"]["certified_blocks"],0)
        self.assertGreater(bm["seconds"]/m["seconds"],2)

    def test_eos_and_short_budget(self):
        for limit in (1,2,3,8,100):
            base,_=simulate(Config(width=1),None,limit=limit,eos=(7,),periodic=True)
            out,m=simulate(Config(),BadDrafter(),limit=limit,eos=(7,),periodic=True)
            self.assertEqual(out,base)
            self.assertLessEqual(len(out),limit)
            self.assertLessEqual(m["accepted"],m["proposed"])

    def test_eos_inside_candidate(self):
        prompt=tuple(range(1,9))*4+(1,2)
        out,m=simulate(Config(warmup_greedy=1),EmptyDrafter(),limit=100,
                       eos=(8,),periodic=True,prompt=prompt)
        self.assertEqual(out,[3,4,5,6,7,8])
        self.assertGreater(m["accepted"],0)

    def test_report_claim_requirements(self):
        _,base=simulate(Config(width=1),None,periodic=True)
        _,spec=simulate(Config(),EmptyDrafter(),periodic=True)
        row=dict(baseline=base,v20=spec,v20_exact=True,baseline_correct=True,v20_correct=True)
        self.assertTrue(summarize([row],["v20"],1,"fast")["v20"]["eligible_for_speedup_claim"])
        self.assertFalse(summarize([row],["v20"],2,"fast")["v20"]["eligible_for_speedup_claim"])
        row["v20_exact"]=False
        self.assertFalse(summarize([row],["v20"],1,"fast")["v20"]["eligible_for_speedup_claim"])


class FakeTensor:
    def __init__(self, value):
        self.value=list(value)

    def numel(self):
        return len(self.value)

    def element_size(self):
        return 4


class AppendOnly:
    def __init__(self):
        self.keys=FakeTensor([1,2])
        self.values=FakeTensor([3,4])
        self.is_initialized=True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values


class Unexpected(AppendOnly):
    def update(self, key_states, value_states):
        self.keys.value.extend(key_states.value)
        return self.keys,self.values


class Recurrent:
    def __init__(self):
        self.conv=FakeTensor([9])
        self.state=FakeTensor([10])


class FakeCache:
    def __init__(self):
        self.layers=[AppendOnly(),Unexpected(),Recurrent()]
        self.offloading=False


class SnapshotTests(unittest.TestCase):
    def test_structural_allowlist(self):
        self.assertTrue(append_only_update(AppendOnly))
        self.assertFalse(append_only_update(Unexpected))

    def test_share_only_exact_append_only_class(self):
        cache=FakeCache()
        clone,bytes_shared=Snapshotter(AppendOnly,FakeCache,True).clone(cache)
        self.assertEqual(bytes_shared,16)
        self.assertIs(clone.layers[0].keys,cache.layers[0].keys)
        self.assertIsNot(clone.layers[1].keys,cache.layers[1].keys)
        self.assertIsNot(clone.layers[2].state,cache.layers[2].state)
        clone.layers[0].keys=FakeTensor([1,2,3])
        clone.layers[1].keys.value.append(99)
        clone.layers[2].conv.value.append(100)
        self.assertEqual(cache.layers[0].keys.value,[1,2])
        self.assertEqual(cache.layers[1].keys.value,[1,2])
        self.assertEqual(cache.layers[2].conv.value,[9])

    def test_full_and_offloading_fallback(self):
        cache=FakeCache()
        clone,n=Snapshotter().clone(cache)
        self.assertEqual(n,0)
        self.assertIsNot(clone.layers[0].keys,cache.layers[0].keys)
        cache.offloading=True
        clone,n=Snapshotter(AppendOnly,FakeCache,True).clone(cache)
        self.assertEqual(n,0)
        self.assertIsNot(clone.layers[0].keys,cache.layers[0].keys)


if __name__=="__main__":
    unittest.main()
