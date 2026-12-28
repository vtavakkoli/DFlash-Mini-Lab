"""CPU checks for V27.1 transaction/fallback and reporting contracts."""
import copy
import unittest
from types import SimpleNamespace
from experiments.qwen.qwen_v271_verify import full_round,sequential,admission,Verifier
from experiments.qwen.qwen_v26_scale_oracle import benchmark
from experiments.qwen.qwen_v24_verify import outcome_points
from experiments.qwen.run_qwen_v271 import summarize
from experiments.qwen.run_qwen_v271_all import parser,tasks
from experiments.qwen.check_qwen_v271_results import claim
from pathlib import Path


def forward(tokens,cache,verify):
    cache=[] if cache is None else cache
    cache.extend(tokens)
    predictions=[t+1 for t in tokens]
    return cache,predictions if verify else predictions[-1:],tokens[-1]


def snapshot(cache):return list(cache),0
def block_forward(tokens,cache):return forward(tokens,cache,True)


class Transactions(unittest.TestCase):
    def test_full_commit_does_not_mutate_original(self):
        cache=[0]
        c,g,n,h,m=full_round(cache,[1,2,3],forward,snapshot,block_forward)
        self.assertEqual((c,g,n,h),([0,1,2,3],3,4,3))
        self.assertEqual(cache,[0]);self.assertEqual(m["calls"],1)
        self.assertEqual(m["replay_tokens"],0);self.assertEqual(m["screened_commits"],2)

    def test_partial_never_feeds_wrong_token(self):
        c,g,n,h,m=full_round([0],[1,2,99,4],forward,snapshot,block_forward)
        self.assertEqual((c,g,n,h),([0,1,2],2,3,2))
        self.assertEqual(m["replay_tokens"],2);self.assertEqual(m["screened_commits"],0)

    def test_boundary_disagreement_is_replayed(self):
        def wrong(tokens,cache):
            c,p,h=block_forward(tokens,cache)
            p[0]=99
            return c,p,h
        c,g,n,_,m=full_round([0],[1,2,3],forward,snapshot,wrong)
        self.assertEqual((c,g,n),([0,1,2,3],3,4))
        self.assertEqual(m["numerical_mismatches"],1)

    def test_failure_falls_back(self):
        def bad(tokens,cache):
            cache.extend(tokens);raise RuntimeError("unsupported route")
        original=[0]
        c,g,n,_,m=full_round(original,[1,2,9],forward,snapshot,bad)
        self.assertEqual((c,g,n),([0,1,2],2,3))
        self.assertEqual(m["backend_failures"],1)

    def test_unadmitted_route_sequential(self):
        v=Verifier(SimpleNamespace(clone=snapshot),None,{})
        c,g,n,_,m=v.round([0],[1,2,3],forward,"full")
        self.assertEqual((c,g,n),([0,1,2,3],3,4))
        self.assertEqual(m["screened_commits"],0);self.assertEqual(m["calls"],3)

    def test_checkpoint_route(self):
        class CP:
            widths={3};target_calls=0
            def round(self,cache,block,sync):
                return list(cache)+block[:2],2,3,2,dict(calls=1,checkpoint_commits=1,replay_tokens_avoided=2)
        v=Verifier(SimpleNamespace(clone=snapshot),None,{},CP())
        c,g,n,_,m=v.round([0],[1,2,9],forward,"checkpoint")
        self.assertEqual((c,g,n),([0,1,2],2,3))
        self.assertEqual(m["screened_commits"],1);self.assertEqual(m["replay_tokens_avoided"],2)

    def test_oracle_callback(self):
        v=Verifier(SimpleNamespace(clone=snapshot),None,{4:dict(backend="original")})
        truth=list(range(1,13))
        y,m=benchmark(forward,[0],len(truth),set(),snapshot,truth,width=4,
                      allowed_widths={4},round_verifier=v.round)
        self.assertEqual(y,truth);self.assertTrue(m["exact_control"])
        self.assertGreater(m["screened_commits"],0)
        self.assertLess(m["target_calls"],len(truth))


class Admission(unittest.TestCase):
    def rows(self):
        return [dict(context=c,seed=s,width=4,backend=b,accepted=k,exact=True,
             p90_seconds=.01 if b=="triton" else .02,median_seconds=.01,samples=2,hits=1,
             numerical=dict(finite=True,max_abs_error=.5)) for c in (64,512) for s in range(2)
             for b in ("original","triton") for k in outcome_points(4)]
    def test_complete_routes(self):
        selected,rows=admission(self.rows(),[4],[64,512],2)
        self.assertEqual(selected[4]["backend"],"triton")
        self.assertEqual(len(rows),8)
    def test_mismatch_and_missing(self):
        rs=self.rows();rs[0]["exact"]=False;rs.pop()
        self.assertEqual(admission(rs,[4],[64,512],2)[0],{})
    def test_nonfinite_or_no_kernel_calls(self):
        rs=self.rows()
        for r in rs:
            if r["backend"]=="triton":r["hits"]=0
            else:r["numerical"]["max_abs_error"]=float("nan")
        self.assertEqual(admission(rs,[4],[64,512],2)[0],{})


class Reporting(unittest.TestCase):
    def test_diagnostic_cannot_claim(self):
        row={"question":"q","repeat":0,"reference_ids":[1,2],"baseline_correct":True,
             "baseline":{"seconds":2.,"tokens":2,"target_calls":2},"baseline_exact":True,"baseline_ids":[1,2],
             "hf_greedy":{"seconds":2.,"tokens":2},"hf_greedy_exact":True,"hf_greedy_ids":[1,2],
             "v271_local":{"seconds":.5,"tokens":2,"target_calls":1,"accepted":1,"proposed":1,"screened_commits":1},
             "v271_local_exact":True,"v271_local_ids":[1,2],"v271_local_correct":True}
        m=summarize([row],["v271_local"],1,"legacy")["v271_local"]
        self.assertTrue(m["all_exact"]);self.assertEqual(m["speedup"],4.)
        self.assertFalse(m["independent_speed_screen"])
        row["v271_local_ids"]=[1,3]
        self.assertFalse(summarize([row],["v271_local"],1,"legacy")["v271_local"]["all_exact"])
        self.assertEqual(claim({},{},"v271_local"),(False,False))

    def test_dtype_transfer_is_explicit(self):
        p=parser();a=p.parse_args(["--checkpoint","x.pt"])
        cmds=dict(tasks(a,Path("logs/x")))
        self.assertIn("--checkpoint",cmds["bfloat16"]);self.assertNotIn("--checkpoint",cmds["float32"])
        a.allow_dtype_transfer=True
        cmds=dict(tasks(a,Path("logs/x")))
        self.assertIn("--allow-dtype-transfer",cmds["float32"])
        self.assertNotIn("--allow-dtype-transfer",cmds["bfloat16"])

if __name__=="__main__":unittest.main()
