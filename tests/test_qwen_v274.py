"""CPU checks for the V27.4 planner, audit, and campaign scheduling."""
import itertools
import tempfile
import unittest
from pathlib import Path
from experiments.qwen.qwen_v274_policy import optimal_plan,survival_from_counts,scheduled_round,diagnose,build_plans
from experiments.qwen.run_qwen_v274_all import split_cpus,Job,campaign_eta,make_jobs,full_reference,SEEDS,CORE,MODELS
from experiments.qwen.qwen_v274_report import audit,external_audit,dram_counters
from experiments.qwen.qwen_v24_train import atomic_json
from tests.test_qwen_v273 import forward,checkpoint

class Planning(unittest.TestCase):
    def test_dp_exact(self):
        cost={1:1.,2:1.3,4:2.1};memory={1:0,2:2,4:4};s=[1.,.8,.6,.4,.3,.2,.1,.05]
        def enumerate_plans(n):
            if n==0:yield []
            for w in cost:
                if w<=n and memory[w]<=2:
                    for tail in enumerate_plans(n-w):yield [w]+tail
        for n in range(1,9):
            def expected(p):
                pos=0;z=0
                for w in p:z+=s[pos]*cost[w];pos+=w
                return z
            result=optimal_plan(n,cost,memory,2,s)
            self.assertAlmostEqual(result["expected_seconds"],min(map(expected,enumerate_plans(n))))
            self.assertLessEqual(result["peak_record_bytes"],2)
            self.assertEqual(sum(result["widths"]),n)
    def test_survival_and_budget(self):
        self.assertEqual(survival_from_counts([10,10,5,0],[10,4,4,0]),[1,5/12,5/12,0])
        self.assertEqual(optimal_plan(4,{1:1,4:.1},{1:0,4:4},0,[1]*4)["widths"],[1]*4)
    def test_scheduled_boundary_and_traffic(self):
        c,n,nxt,_,m=scheduled_round([0],[1,2,3,4,99,1],forward,checkpoint,[2,2,2],lambda:None)
        self.assertEqual((c,n,nxt),([0,1,2,3,4],4,0))
        self.assertEqual(m["checkpoint_bytes"],2048)
        self.assertEqual(m["record_write_bytes"],4096)
    def test_diagnostics(self):
        d=diagnose(dict(complete=True,selected={"4":{}},rows=[dict(width=4,backend="torch",exact=False,
            reason="mismatch",numerical=dict(position_max_abs_error=[.2,.01],reference_gaps=[.3,.5],argmax_mismatch_positions=[0]))]))
        self.assertEqual(d["groups"]["rows:torch:w4"]["uncertified_margin_positions"],1)
        self.assertEqual(d["groups"]["rows:torch:w4"]["argmax_mismatches"],1)
    def test_calibrated_plan(self):
        p=build_plans(dict(greedy=[dict(median_seconds=1.)],checkpoint_rows=[
            dict(width=2,exact=True,median_seconds=.5,phases=dict(checkpoint_bytes=16))]),{2},4,16,{"survival":[1]*4})
        self.assertEqual(p[4]["widths"],[2,2])

def fixture():
    r=dict(prompt_id="p",repeat=0,topic="topic",prompt_ids=[0],reference_ids=[1,2],max_tokens=512,
        methods={n:dict(ids=[1,2],seconds=1.,exact=True,trace="trace",peak_record_bytes=0) for n in CORE})
    return dict(expected=1,suite="confirmation",rows=[r],environment=dict(model=MODELS["2b"],dtype="float32",revision="a"*40,gpu="NVIDIA A30"),summary=dict(methods={n:{} for n in CORE}))

class Reporting(unittest.TestCase):
    def test_raw_mismatch_blocks_speed(self):
        d=fixture();d["rows"][0]["methods"]["chunk4_w32"]["ids"]=[1,3]
        r=audit(d)
        self.assertFalse(r["methods"]["chunk4_w32"]["complete_exact"])
        self.assertFalse(r["comparisons"]["chunk4_w32_vs_baseline"]["comparable"])
        self.assertIsNone(r["methods"]["baseline"]["peak_allocated_bytes"])
    def test_trace_required(self):
        d=fixture();d["rows"][0]["methods"]["checkpoint_w32"]["trace"]="different"
        self.assertFalse(audit(d)["comparisons"]["checkpoint_w32_vs_record_replay_w32"]["comparable"])
    def test_external_matched(self):
        r=fixture()
        d=dict(reference_sha256="hash",observed_gpu="NVIDIA A30",observed_dtype="float32",status="complete",settings=dict(
            model=MODELS["2b"],revision="a"*40,dtype="float32",max_num_seqs=1,tensor_parallel_size=1,enable_prefix_caching=False),
            rows=[dict(prompt_id="p",repeat=0,ids=[1,2],seconds=.5)])
        self.assertTrue(external_audit(d,r,"hash")["eligible"])
        d["rows"][0]["ids"]=[1]
        self.assertFalse(external_audit(d,r,"hash")["eligible"])
    def test_counters(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"out.csv"
            p.write_text('==PROF==\n"Metric Name","Metric Unit","Metric Value"\n"dram__bytes_read.sum","byte","1,200"\n"dram__bytes_write.sum","byte","200"\n')
            self.assertEqual(dram_counters(p),{"dram__bytes_read.sum":1200,"dram__bytes_write.sum":200})

class Scheduling(unittest.TestCase):
    def test_fair_cpus(self):
        a=split_cpus(range(340),8,320)
        self.assertEqual(list(map(len,a)),[40]*8);self.assertEqual(len(set(itertools.chain(*a))),320)
        with self.assertRaises(ValueError):split_cpus(range(2),8,320)
    def test_dependency_eta(self):
        a=Job("a","bench",Path("a"),status="running");b=Job("b","bench",Path("b"),deps=["a"])
        self.assertEqual(campaign_eta([a,b],dict(a=20,b=40),8),60)
    def test_attach_identity(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"confirmation.json";d=fixture();d["expected"]=100
            d["environment"].update(seed=SEEDS[0],stage="confirm",repeats=2)
            r=d["rows"][0];d["rows"]=[dict(r,prompt_id=str(i),repeat=j) for i in range(50) for j in range(2)]
            atomic_json(p,d);self.assertTrue(full_reference(p,SEEDS[0],"a"*40))
            self.assertFalse(full_reference(p,SEEDS[1],"a"*40))
            d["rows"].pop();atomic_json(p,d);self.assertFalse(full_reference(p,SEEDS[0],"a"*40))
    def test_campaign(self):
        jobs=make_jobs(Path("new"),Path("old"),{"2b":"a"*40,"0.8b":"b"*40})
        self.assertEqual(len(jobs),25)
        self.assertEqual(sum(j.status=="attaching" for j in jobs),3)
        self.assertEqual(sum(j.kind=="external" for j in jobs),3)

if __name__=="__main__":unittest.main()
