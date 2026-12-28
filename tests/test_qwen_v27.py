import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from experiments.qwen.qwen_v27_verify import replay_plan,select_widths,verify_round,Router,choose,continuation_mismatch
from experiments.qwen.qwen_v27_train import window_indices,curriculum,evaluation_cases
from experiments.qwen.run_qwen_v27 import parser,check_args,summarize
from experiments.qwen.run_qwen_v27_all import parser as launch_parser,check_args as launch_check,make_tasks,pilot_admission,MODELS
from experiments.qwen.check_qwen_v27_results import multi_seed

class FakeRouter:
    strict=False
    def __init__(self,low=False,replay_wrong=False):
        self.selected={2:{},3:{},4:{}}
        self.snapshot=SimpleNamespace(clone=lambda c:(c[:],0))
        self.low=low;self.replay_wrong=replay_wrong
    def single(self,t,c):
        c.append(t);return c,[t+1],None
    def block(self,b,c):
        c.extend(b);return c,[t+1 for t in b],None,[1.]*len(b)
    def guarded(self,w,gaps,positions=None):return not self.low
    def replay(self,c,b):
        for t in b:c,p,h=self.single(t,c)
        return c,p[-1],None,len(b),0,not self.replay_wrong

class VerifyTests(unittest.TestCase):
    def test_continuation_alignment(self):
        for w in (2,4,8,16,32,33):
            truth=list(range(100,100+w+3))
            seen=[]
            def single(token,cache):
                seen.append(token)
                return cache,[token+1],None
            self.assertIsNone(continuation_mismatch(single,None,truth[w],truth,w))
            self.assertEqual(seen,truth[w:w+2])
            for bad in (0,1):
                calls=[]
                def wrong(token,cache):
                    j=len(calls);calls.append(token)
                    return cache,[token+1+(j==bad)],None
                self.assertEqual(continuation_mismatch(wrong,None,truth[w],truth,w),
                    dict(offset=w+bad,expected=truth[w+bad+1],actual=truth[w+bad+1]+1,stage="continuation"))
            with self.assertRaises(ValueError):
                continuation_mismatch(single,None,truth[w],truth[:-1],w)

    def test_intermediate_width_best(self):
        self.assertEqual(replay_plan({1:1,2:1.2,3:1.1,4:2.5},6),(2.2,[3,3]))
        self.assertEqual(sorted(replay_plan({1:1,2:1.2},3)[1]),[1,2])
    def test_width_admission(self):
        r=lambda w,b,e,h,s:dict(width=w,backend=b,exact=e,hits=h,seconds=s,max_logit_error=.01,min_candidate_margin=.2)
        rows=[r(2,"original",True,0,2.),r(2,"triton",True,1,1.),r(3,"triton",True,0,1.),
              r(4,"original",True,0,2.),r(4,"original",False,0,2.)]
        self.assertEqual(select_widths(rows,[2,3,4])[2]["backend"],"triton")
        self.assertEqual(set(select_widths(rows,[2,3,4])),{2})
    def test_commit_and_replay(self):
        r=FakeRouter();base=[0]
        c,g,n,h,m=verify_round(r,base,[1,2,3,4])
        self.assertEqual((c,g,n),([0,1,2,3,4],4,5));self.assertEqual(base,[0]);self.assertEqual(m["guarded_accepted"],3)
        c,g,n,h,m=verify_round(r,base,[1,2,9,10])
        self.assertEqual((c,g,n),([0,1,2],2,3));self.assertEqual(base,[0]);self.assertEqual(m["replay_tokens"],2)
    def test_low_margin_and_inconsistent_replay(self):
        for r in (FakeRouter(low=True),FakeRouter(replay_wrong=True)):
            c,g,n,h,m=verify_round(r,[0],[1,2,9,10])
            self.assertEqual((c,g,n),([0,1,2],2,3));self.assertEqual(m["guard_fallbacks"],1)
            self.assertEqual(m["guarded_accepted"],0)
    def test_backend_exception_falls_back(self):
        r=FakeRouter();r.routes=__import__("collections").Counter()
        def fail(*args):raise RuntimeError("unsupported test kernel")
        r.block=fail
        c,g,n,h,m=verify_round(r,[0],[1,2,9,10])
        self.assertEqual((c,g,n),([0,1,2],2,3));self.assertEqual(m["backend_failures"],1)

    def test_replay_checks_internal_ids(self):
        r=FakeRouter()
        r.routes=__import__("collections").Counter();r.plans={3:(1.,[3])}
        def bad(b,c):c.extend(b);return c,[7,3,4],None,[1.,1.,1.]
        r.block=bad
        c,n,h,calls,fallback,consistent=Router.replay(r,[0],[1,2,3])
        self.assertTrue(consistent);self.assertEqual(c,[0,1,2,3]);self.assertEqual(n,4);self.assertEqual(fallback,1)

    def test_cost_controller(self):
        r=SimpleNamespace(selected={2:{},4:{}},estimate=lambda w,j:.01 if j==w-1 else .02)
        self.assertEqual(choose(r,[1.,1.,1.],{1:.001,3:.002},.03,0.,1.05,3)["horizon"],3)
        self.assertIsNone(choose(r,[0.,0.,0.],{1:.01,3:.01},.01,0.,1.05,3))

class TrainTests(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(window_indices([5,2,6],3,1),[0,1,7,8,9])
        self.assertEqual(window_indices([3,5],3,2),[3])
    def test_curriculum(self):
        self.assertEqual([curriculum(s,100,32) for s in (1,21,41,61,100)],[4,8,16,32,32])
        self.assertEqual(curriculum(100,100,16),16)
        self.assertFalse({x[1] for x in evaluation_cases("pilot")}&{x[1] for x in evaluation_cases("confirmation")})
        self.assertEqual(len(evaluation_cases("confirmation")),50)
    def test_plan(self):
        p=launch_parser();a=p.parse_args(["--stage","pilot"]);launch_check(p,a)
        jobs=make_tasks(a,Path("logs/test"),["2b"]);self.assertEqual(len(jobs),4)
        self.assertEqual(a.teacher_tokens,65536)
        a=p.parse_args(["--stage","full","--caps","32","--override-pilot-gate"]);launch_check(p,a)
        self.assertEqual(a.teacher_tokens,262144)
        self.assertEqual(len(make_tasks(a,Path("logs/test"),["2b","4b"])),18)
        p=parser();a=p.parse_args(["--experiment","profile"]);check_args(p,a)

class ClaimsTests(unittest.TestCase):
    def test_claim_excludes_oracle_and_strict(self):
        names=["baseline","hf_greedy","v27_32","v27_strict","oracle_w32_p1"]
        rows=[]
        for i in range(3):
            r=dict(question=str(i))
            for n in names:
                r[n]=dict(seconds=2. if n in names[:2] else .5,tokens=32,
                    accepted=4,proposed=10,rounds=1,guarded_accepted=4)
                r[n+"_exact"]=True
            rows.append(r)
        s=summarize(rows,names,3)
        self.assertTrue(s["v27_32"]["eligible_for_speedup_claim"])
        self.assertFalse(s["v27_strict"]["eligible_for_speedup_claim"])
        self.assertFalse(s["oracle_w32_p1"]["eligible_for_speedup_claim"])
        rows[0]["v27_32_exact"]=False
        self.assertFalse(summarize(rows,names,3)["v27_32"]["eligible_for_speedup_claim"])
    def test_pilot_audit(self):
        rows=[dict(question=q,repeat=0,baseline_ids=[1,2],v27_32_ids=[1,2],hf_greedy_ids=[1,2],v27_strict_ids=[1,2],
                    baseline_exact=True,v27_32_exact=True,hf_greedy_exact=True,v27_strict_exact=True)
              for _,q,_ in evaluation_cases("pilot")]
        summary=dict(completed=16,expected=16,all_exact=True,speedup=1.2,accepted=50,guarded_accepted=40,
                     regressions=0,hf_interval=dict(low=1.1))
        d=dict(config=dict(suite="pilot",experiment="eval",horizon=32,tokens=128),
               environment=dict(model=MODELS["2b"],dtype="bfloat16",checkpoint_sha256="hash",training_config=dict(teacher_tokens=65536)),
               rows=rows,summary={"v27_32":summary,"hf_greedy":summary,"v27_strict":summary})
        self.assertIsNotNone(pilot_admission(d,"2b","bfloat16",32,1.))
        rows[0]["v27_32_ids"]=[1,3]
        self.assertIsNone(pilot_admission(d,"2b","bfloat16",32,1.))
    def test_multi_seed(self):
        r=[dict(seed=s,checkpoint=str(s),teacher_tokens=262144,corpus_sha256="x",revision=None,resolved_revision=None,
                policy={},accuracy_pass=True,independent_pass=True,two_x=True) for s in (1,2,3)]
        self.assertTrue(multi_seed(r,[1,2,3])["two_x_confirmed"])
        r[0]["two_x"]=False;self.assertFalse(multi_seed(r,[1,2,3])["two_x_confirmed"])
        self.assertFalse(multi_seed(r[:2],[1,2,3])["complete"])

@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch unavailable")
class TorchTests(unittest.TestCase):
    def test_long_loss_and_token_bank(self):
        import torch
        from experiments.qwen.qwen_v27_train import Bank,expected_prefix_loss
        from experiments.qwen.qwen_v26_causal import make_prefix
        records=[dict(tokens=torch.arange(40)%8,hidden=torch.randn(40,16).half(),
                      soft_ids=torch.arange(8).expand(40,-1).int(),soft_probs=torch.full((40,8),.125).half())]
        b=Bank(records,32,2);b.bind(list(range(8)),8)
        net=make_prefix(16,8,32,dim=16,layers=1,prefix_decay=.95)
        a=SimpleNamespace(temperature=2.,kd_weight=.5,hidden_weight=.5,survival_weight=.5)
        for k in (16,32):
            loss,m=expected_prefix_loss(net,*b.batch(torch.tensor([0,1]),k,"cpu"),a,.7)
            self.assertTrue(torch.isfinite(loss));loss.backward();self.assertEqual(m["active_horizon"],k)

if __name__=="__main__":unittest.main()
