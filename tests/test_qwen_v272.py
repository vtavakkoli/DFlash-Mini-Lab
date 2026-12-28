import copy
import random
import unittest
from pathlib import Path
from experiments.qwen.qwen_v272_cases import cases,case_digest,repetition,quality_starts
from experiments.qwen.qwen_v272_baselines import Assistant,compare,tokenizer_compatible
from experiments.qwen.qwen_v272_train import training_horizon
from experiments.qwen.run_qwen_v272_all import parser,check_args,tasks
from experiments.qwen.check_qwen_v272_results import exact_rows,multi_seed

class FrozenCases(unittest.TestCase):
    def test_sizes_and_disjoint(self):
        for name,n in (("fast",50),("confirmation",50),("longform",20)):
            self.assertEqual(len(cases(name)),n)
            self.assertEqual(len({q for _,q,_ in cases(name)}),n)
            self.assertEqual(len(case_digest(name)),64)
        self.assertEqual(len({q for s in ("fast","confirmation","longform") for _,q,_ in cases(s)}),120)
    def test_repetition_and_eos(self):
        self.assertEqual(repetition(list(range(64)),{63},64)["stratum"],"low")
        self.assertTrue(repetition(list(range(64)),{63},64)["eos_terminated"])
        self.assertEqual(repetition([1,2]*32,{99},64)["tail_period"],2)
        self.assertEqual(repetition([1,2]*32,{99},64)["stratum"],"high")
        self.assertEqual(quality_starts(list(range(65)),32),list(range(33)))
        self.assertLess(len(quality_starts([1,2]*100,32)),10)
    def test_horizon_curriculum(self):
        rng=random.Random(3)
        self.assertEqual(training_horizon(1,100,32,rng),3)
        seen={training_horizon(80,100,32,rng) for _ in range(500)}
        self.assertEqual(seen,{1,3,7,15,32})

def snapshot(cache):return list(cache),0
def forward(tokens,cache,hidden=False):
    return list(cache or [])+list(tokens),[x+1 for x in tokens],None

class V:
    selected={2:"original",4:"original",8:"original"}
    cp=None
    def round(self,cache,block,f,mode):
        good=1
        for x,y in zip(block,block[1:]):
            if x+1!=y:break
            good+=1
        state,p,h=f(block[:good],cache)
        return state,good,p[-1],h,dict(calls=1,screened_commits=1)

class Baselines(unittest.TestCase):
    def test_assistant_cache_full_commit_and_reject(self):
        a=Assistant(forward,snapshot)
        self.assertEqual(a.propose([1,2],3,3,set()),[4,5,6])
        a.commit([3,4,5,6]);self.assertEqual(a.cache,[1,2,3,4,5]);self.assertEqual(a.aligned,5)
        self.assertEqual(a.propose([1,2,3,4,5,6],7,3,set()),[8,9,10])
        a.commit([7,8]);self.assertEqual(a.cache,[1,2,3,4,5,6,7])
        self.assertEqual(a.propose([1,2,3,4,5,6,7,8],9,2,set()),[10,11])
    def test_draft_verified_and_eos(self):
        for a in (None,Assistant(forward,snapshot),Assistant(lambda t,c,h: (list(c or [])+list(t),[x+2 for x in t],None),snapshot)):
            y,m=compare(forward,[1,2],20,{11},V(),8,assistant=a)
            self.assertEqual(y,list(range(3,12)))
            self.assertGreater(m["target_calls"],0)
            if a and a.forward==forward:self.assertGreater(m["accepted"],0)
    def test_tokenizer_compatibility(self):
        class T:
            eos_token_id=1;all_special_ids=[1]
            def get_vocab(self):return {"a":0,"eos":1}
        a=T();b=T();self.assertTrue(tokenizer_compatible(a,b))
        b.eos_token_id=0;self.assertFalse(tokenizer_compatible(a,b))

class Audit(unittest.TestCase):
    def sample(self):
        rows=[];names=["baseline","hf_greedy","v271_hybrid"]
        for group,q,_ in cases("confirmation"):
            for rep in range(2):
                ids=[4,5,99]
                row=dict(question=q,category=group,repeat=rep,reference_ids=ids,repetition=repetition(ids,{99},128))
                for n in names:row.update({n:dict(seconds=1.,tokens=3),n+"_ids":list(ids),n+"_exact":True})
                rows.append(row)
        return dict(suite="confirmation",eos_aware=True,promptset_sha256=case_digest("confirmation"),
            repeats=2,token_limit=128,expected=100,rows=rows,environment=dict(eos_ids=[99])),names
    def test_frozen_audit(self):
        data,names=self.sample();self.assertTrue(exact_rows(data,"confirmation",names))
        bad=copy.deepcopy(data);bad["rows"][0]["v271_hybrid_ids"]=[4,6,99]
        self.assertFalse(exact_rows(bad,"confirmation",names))
        bad=copy.deepcopy(data);bad["rows"][0]["question"]="different"
        self.assertFalse(exact_rows(bad,"confirmation",names))
        bad=copy.deepcopy(data);bad["rows"].pop()
        self.assertFalse(exact_rows(bad,"confirmation",names))
    def test_no_single_seed_claim(self):
        one=dict(model="2b",dtype="float32",seed=1,checkpoint="a",schema="v271-shared-prefix-2",
            revision="b"*40,revision_pinned=True,general_purpose_confirmed=True,two_x_confirmed=True,learned_contribution_confirmed=True)
        self.assertFalse(next(multi_seed([one]))["three_seed_two_x"])
        self.assertTrue(next(multi_seed([dict(one,seed=i,checkpoint=str(i)) for i in range(3)]))["three_seed_two_x"])
        self.assertFalse(next(multi_seed([one,one,one]))["three_seed_two_x"])

class Scheduling(unittest.TestCase):
    def test_dependencies_and_reuse(self):
        p=parser();a=p.parse_args(["--stage","full","--models","0.8b","2b","4b","--seeds","2701","2702",
            "--reuse","2b:2701=old.pt","--dry-run"]);check_args(p,a)
        ts=tasks(a,Path("logs/test"));self.assertEqual(len(ts),11)
        m={x["name"]:x for x in ts}
        self.assertEqual(m["2b-seed2701-eval"]["deps"],[])
        self.assertEqual(m["4b-seed2702-eval"]["deps"],["4b-seed2702-train"])
        self.assertIn("Qwen/Qwen3.5-0.8B",m["4b-seed2702-eval"]["cmd"])

if __name__=="__main__":unittest.main()
