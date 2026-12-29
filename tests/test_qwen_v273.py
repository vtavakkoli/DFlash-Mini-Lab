"""CPU-only recovery, matching, EOS and evidence-gate tests."""
import unittest
from experiments.qwen.qwen_v273_ablation import decode,chunk_round,paired
from experiments.qwen.qwen_v271_verify import full_round

def forward(tokens,cache,verify):
    cache=list(cache or [])+list(tokens)
    p=[(x+1)%5 for x in tokens]
    return cache,p if verify else p[-1:],None

def checkpoint(cache,block,sync):
    c,p,h=forward(block,cache,True);good=1
    for guessed,next_token in zip(block[1:],p):
        if guessed!=next_token:break
        good+=1
    return list(cache)+block[:good],good,p[good-1],h,dict(calls=1,checkpoint_bytes=1024*len(block),
        checkpoint_commits=1,replay_tokens_avoided=good if good<len(block) else 0)

def full(cache,block,f,sync):
    return full_round(cache,block,f,lambda c:(list(c),0),lambda b,c:f(b,c,True))

class Recovery(unittest.TestCase):
    def test_boundary_rejection_before_second_chunk(self):
        c,n,nxt,_,m=chunk_round([0],[1,2,3,4,99,1],forward,checkpoint,{2,4},4,lambda:None)
        self.assertEqual((c,n,nxt),([0,1,2,3,4],4,0))
        self.assertEqual(m["calls"],1)
        self.assertEqual(m["checkpoint_bytes"],4096)

    def test_inside_rejection_and_peak(self):
        c,n,nxt,_,m=chunk_round([0],[1,2,3,4,0,9,2,3],forward,checkpoint,{2,4},4,lambda:None)
        self.assertEqual((c,n,nxt),([0,1,2,3,4,0],5,1))
        self.assertEqual(m["calls"],2)
        self.assertEqual(m["checkpoint_bytes"],4096)

    def test_lookup_matched_trace_and_eos(self):
        prompt=[0,1,2,3,4]*5+[0]
        a,ma=decode(forward,prompt,25,{4},full,{2,4,8},8)
        b,mb=decode(forward,prompt,25,{4},lambda c,z,f,s:checkpoint(c,z,s),{2,4,8},8)
        self.assertEqual(a,[1,2,3,4]);self.assertEqual(a,b);self.assertEqual(ma["trace"],mb["trace"])
        self.assertGreater(mb["checkpoint_commits"],0)
        self.assertLessEqual(mb["peak_record_bytes"],8192)

    def test_unsupported_cap(self):
        with self.assertRaises(ValueError):decode(forward,[0],8,set(),full,{2,4},8)

    def test_pairs_fail_closed(self):
        a=dict(seconds=1,exact=True,trace="a",partial_rounds=1,checkpoint_commits=1)
        b=dict(seconds=2,exact=True,trace="a",replay_tokens=5)
        rows=[dict(prompt_id=i,topic=str(i),methods={"cp":a,"replay":b}) for i in range(5)]
        r=paired(rows,"cp","replay",5,True)
        self.assertTrue(r["recovery_gain_screen"]);self.assertEqual(r["speedup"],2)
        self.assertFalse(paired(rows,"cp","replay",6,True)["comparable"])
        b["trace"]="b";self.assertFalse(paired(rows,"cp","replay",5,True)["comparable"])
        b["trace"]="a";a["numerical_mismatches"]=1
        self.assertFalse(paired(rows,"cp","replay",5,True)["comparable"])

if __name__=="__main__":unittest.main()
