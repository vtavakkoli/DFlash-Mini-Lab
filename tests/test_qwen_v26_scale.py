"""Pure end-to-end control-flow tests; optional CUDA single-token math test."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from qwen_v26_scale_oracle import benchmark,injected_block,lookup,delay_projection,oracle_cases
from qwen_v26_scale_cuda import greedy
from qwen_v26_scale_corpus import write_corpus,records
from qwen_v26_corpus import confirmation_cases
from run_qwen_v26_scale import parser,check_args,oracle_specs,summarize
from run_qwen_v26_scale_all import parser as launch_parser,check_args as launch_check,make_tasks,oracle_admission,MODELS
from check_qwen_v26_scale_results import multi_seed,seed_record
from qwen_v25_kernels import triton

HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:import torch


class TestOracle(unittest.TestCase):
    @staticmethod
    def forward(tokens,cache,verify):
        cache=[] if cache is None else cache
        cache.extend(tokens)
        pred=[x+1 for x in tokens] if verify else [tokens[-1]+1]
        return cache,pred,None
    @staticmethod
    def snapshot(cache):return list(cache),0

    def test_exact_oracle_and_forced_rejection(self):
        truth,base=greedy(self.forward,[5],30,set())
        for fraction in (0.,.25,.5,.75,1.):
            out,m=benchmark(self.forward,[5],30,set(),self.snapshot,truth=truth,width=8,
                            fraction=fraction,allowed_widths={2,4,8})
            self.assertEqual(out,truth)
            self.assertTrue(m["exact_control"])
            self.assertTrue(m["diagnostic_only"])
            if fraction==0:
                self.assertEqual(m["accepted"],0)
                self.assertGreater(m["replays"],0)
            if fraction==1:
                self.assertEqual(m["proposed"],m["accepted"])
                self.assertLess(m["target_calls"],base["target_calls"])
        self.assertEqual(injected_block([6,7,8,9],0,4,.5),([6,7,8,0],2))

    def test_eos_and_anchor_mismatch(self):
        truth,_=greedy(self.forward,[1],30,{7})
        out,m=benchmark(self.forward,[1],30,{7},self.snapshot,truth=truth,width=8,fraction=1)
        self.assertEqual(out,truth);self.assertEqual(out[-1],7)
        out,m=benchmark(self.forward,[1],30,{7},self.snapshot,truth=[99,100],width=8)
        self.assertFalse(m["exact_control"])

    def test_prompt_lookup_and_delay(self):
        self.assertEqual(lookup([1,2,3,1,2],3),[3,1,2])
        self.assertEqual(lookup([0,1,2],4),[])
        self.assertAlmostEqual(delay_projection(1.,10,[2.])[0]["seconds"],1.02)
        specs=oracle_specs([2,4,8],[0.,.5],{2,4,8},{2,4},1.)
        self.assertIn("oracle_full_w8_p1",specs)
        self.assertNotIn("oracle_checkpoint_w8_p1",specs)
        self.assertTrue(any("delay" in k for k in specs))

    def test_disjoint_prompts(self):
        self.assertFalse({x[1] for x in oracle_cases()}&{x[1] for x in confirmation_cases()})
        self.assertEqual(len(oracle_cases()),10)


class TestPlan(unittest.TestCase):
    def test_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"input.jsonl";src.write_text('{"document_id":"sample","text":"A local narrative."}\n')
            dst=Path(d)/"corpus.jsonl"
            m=write_corpus(dst,src);m2=write_corpus(dst,src)
            self.assertEqual(m,m2);self.assertGreater(m["authored"],1000)
            self.assertEqual(m["external"],1)
            rec=records(src);self.assertEqual(rec[-1]["document_id"],"external:sample")
    def test_cli_and_dag(self):
        p=parser();a=p.parse_args([]);check_args(p,a)
        p=launch_parser();a=p.parse_args(["--stage","confirm","--override-oracle-gate"]);launch_check(p,a)
        jobs=make_tasks(a,Path("logs/test"),list(MODELS))
        self.assertEqual(len(jobs),27)
        self.assertEqual(len([j for j in jobs if j["name"].endswith("-train")]),9)
        for job in jobs:
            if job["name"].endswith("-compare"):
                self.assertEqual(len(job["deps"]),1)
                self.assertIn("--checkpoint",job["cmd"])
        a=p.parse_args(["--stage","smoke"]);launch_check(p,a)
        jobs=make_tasks(a,Path("logs/test"),["0.8b"])
        self.assertEqual(len(jobs),4)
        self.assertIn("ceiling",jobs[0]["cmd"])
        self.assertTrue(all(j["name"].startswith("0.8b") for j in jobs))

    def test_oracle_gate(self):
        m=dict(completed=10,expected=10,all_exact=True,controlled_fraction=1.,physical_delay_ms=0.,
               accepted=100,acceptance=1.,speedup_vs_optimized_greedy=2.3)
        data=dict(environment=dict(target=MODELS["2b"],dtype="bfloat16"),
            config=dict(experiment="oracle",suite="ceiling",repeats=2,limit=5,tokens=128),
            summary={"baseline":m,"optimized_greedy":m,"oracle_full_w8_p1":m})
        self.assertEqual(oracle_admission(data,MODELS["2b"],"bfloat16",2.)[0],2.3)
        self.assertIsNone(oracle_admission(data,MODELS["2b"],"float32",2.))
        self.assertIsNone(oracle_admission(data,MODELS["2b"],"bfloat16",2.5))
        data["config"]["repeats"]=1
        self.assertIsNone(oracle_admission(data,MODELS["2b"],"bfloat16",2.))


class TestClaims(unittest.TestCase):
    def test_oracle_never_claim(self):
        m=dict(seconds=1.,tokens=16,target_calls=16,proposed=0,accepted=0,rounds=0)
        oracle=dict(m,seconds=.4,accepted=10,proposed=10,rounds=2,controlled_fraction=1.,mode="full",width=8,delay_ms=0.)
        rows=[dict(question=str(i),baseline=m,optimized_greedy=m,oracle_full_w8_p1=oracle,
            baseline_exact=True,optimized_greedy_exact=True,oracle_full_w8_p1_exact=True) for i in range(3)]
        s=summarize(rows,["baseline","optimized_greedy","oracle_full_w8_p1"],3,[0.,1.])
        self.assertFalse(s["oracle_full_w8_p1"]["eligible_for_speedup_claim"])
        self.assertAlmostEqual(s["oracle_full_w8_p1"]["speedup_vs_optimized_greedy"],2.5)
        self.assertEqual(len(s["oracle_full_w8_p1"]["projected_delay_sensitivity"]),2)

    def test_multi_seed(self):
        records=[]
        for seed in (1,2,3):
            ea=dict(target=MODELS["2b"],dtype="bfloat16",training_seed=seed,checkpoint_sha256=str(seed),
                    training_config={"teacher_tokens":262144},corpus={"local_corpus_sha256":"same"})
            a=dict(completed=50,expected=50,all_exact=True,accuracy=.52,baseline_accuracy=.52,regressions=0)
            c=dict(completed=100,expected=100,all_exact=True,accepted=100,regressions=0,
                   speedup_vs_optimized_greedy=2.2,eligible_for_speedup_claim=True,
                   paired_95pct_interval_vs_optimized_greedy=dict(low=2.1,high=2.3,prompts=50,clusters=10))
            def rows(repeats):
                return [dict(question=str(i),repeat=j,baseline_ids=[1,2],optimized_greedy_ids=[1,2],v26_adaptive_ids=[1,2],
                    baseline_exact=True,optimized_greedy_exact=True,v26_adaptive_exact=True) for i in range(50) for j in range(repeats)]
            ac=dict(environment=ea,rows=rows(1),config=dict(suite="fast"),summary={"v26_adaptive":a,"baseline":a,"optimized_greedy":a})
            co=dict(environment=ea,rows=rows(2),config=dict(suite="confirmation",repeats=2,source="latent"),
                    summary={"v26_adaptive":c,"baseline":c,"optimized_greedy":c})
            records.append(seed_record(ac,co,MODELS["2b"],"bfloat16",seed))
        self.assertTrue(multi_seed(records,[1,2,3])["two_x_confirmed"])
        self.assertFalse(multi_seed(records[:2],[1,2,3])["two_x_confirmed"])
        records[0]["checkpoint"]="2"
        self.assertFalse(multi_seed(records,[1,2,3])["two_x_confirmed"])


@unittest.skipUnless(HAS_TORCH and triton is not None and torch.cuda.is_available(),"CUDA/Triton unavailable")
class TestNativeCuda(unittest.TestCase):
    def test_single_token(self):
        from qwen_v26_scale_cuda import supported,one_token
        torch.manual_seed(4)
        q,k,v=[torch.randn(1,1,2,16,device="cuda") for _ in range(3)]
        g=-torch.rand(1,1,2,device="cuda");beta=torch.rand_like(g)
        initial=torch.randn(1,2,16,16,device="cuda")
        kw=dict(g=g,beta=beta,initial_state=initial,output_final_state=True,use_cache=True)
        self.assertTrue(supported(q,k,v,g,beta,initial,kw))
        y,state=one_token(q,k,v,**kw)
        s=initial*g[:,0,:,None,None].exp()
        delta=(v[:,0]-(s*k[:,0,...,None]).sum(-2))*beta[:,0,:,None]
        s=s+k[:,0,...,None]*delta[...,None,:]
        expected=(s*q[:,0,...,None]/4).sum(-2)[:,None]
        self.assertTrue(torch.allclose(y,expected,rtol=3e-4,atol=3e-4))
        self.assertTrue(torch.allclose(state,s,rtol=3e-4,atol=3e-4))

if __name__=="__main__":unittest.main()
