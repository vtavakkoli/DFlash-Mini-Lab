"""V16: adaptive transactional speculation and independent FastEval-50.
Run on CUDA with the same environment as V15. No external dataset required.
"""
import argparse
import copy
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.qwen.run_qwen_v15 import Drafter, TRAIN

def cases():
    out = []
    rng = random.Random(16050)
    for i in range(10):
        a,b = rng.randint(12,99),rng.randint(2,12)
        out.append(("arithmetic", f"What is {a} multiplied by {b}?", str(a*b)))
    for i in range(10):
        a,b,c = rng.sample(range(10,100),3)
        out.append(("reasoning", f"Which is the largest integer: {a}, {b}, {c}?", str(max(a,b,c))))
    for country,city in [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Canada","Ottawa"),("Egypt","Cairo"),("Norway","Oslo"),("Spain","Madrid"),("Portugal","Lisbon"),("Greece","Athens"),("Finland","Helsinki")]:
        out.append(("knowledge",f"What is the capital of {country}?",city))
    for word in ["planet","garden","window","silver","orange","forest","pencil","bridge","winter","camera"]:
        out.append(("extraction",f"Return the first three letters of the word {word}.",word[:3]))
    for i in range(10):
        a,b = rng.randint(1,20),rng.randint(1,20)
        out.append(("code",f"What integer does Python expression ({a} + {b}) % 7 evaluate to?",str((a+b)%7)))
    return out

class Index:
    def __init__(self, seq):
        self.seq = list(seq)
        self.ends = defaultdict(list)
        for end in range(1,len(seq)+1):
            self.add(end)
    def add(self,end):
        for n in range(4,min(12,end)+1):
            self.ends[tuple(self.seq[end-n:end])].append(end)
    def extend(self,tokens):
        for t in tokens:
            self.seq.append(t)
            self.add(len(self.seq))
    def propose(self,next_id,k):
        tail = self.seq[-11:]+[next_id]
        for n in range(min(12,len(tail)),3,-1):
            ends = self.ends.get(tuple(tail[-n:]))
            if ends and ends[-1] < len(self.seq):
                return self.seq[ends[-1]:ends[-1]+k]
            if ends and len(ends)>1:
                return self.seq[ends[-2]:ends[-2]+k]
        return []

@torch.inference_mode()
def generate(model, ids, limit, eos, drafter=None, max_width=64, mode="combined"):
    device=ids.device
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    calls=accepted=proposed=0
    output=[]
    seq=ids[0].tolist()
    index=Index(seq) if drafter is not None and mode!="ngram" else None
    width=min(8,max_width)
    def forward(tokens,cache=None):
        nonlocal calls
        calls+=1
        return model(input_ids=torch.tensor([tokens],device=device),past_key_values=cache,use_cache=True)
    state=forward(seq)
    cache=state.past_key_values
    next_id=int(state.logits[0,-1].argmax())
    while len(output)<limit:
        if next_id in eos:
            output.append(next_id)
            break
        k=min(width-1,limit-len(output)-1)
        draft=[]
        if drafter is not None and k>0:
            if index is not None:
                draft=index.propose(next_id,k)
            if not draft and mode!="local":
                draft=drafter.propose(seq+[next_id],k)
        block=[next_id]+draft
        for j,t in enumerate(block):
            if t in eos:
                block=block[:j+1]
                break
        proposed+=len(block)-1
        good=1
        if len(block)>1:
            trial=copy.deepcopy(cache)
            result=forward(block,trial)
            predicted=result.logits[0,:-1].argmax(-1).tolist()
            for guess,truth in zip(block[1:],predicted):
                if guess!=truth:
                    break
                good+=1
            accepted+=good-1
            if good!=len(block):
                result=forward(block[:good],cache)
                width=max(2,width//2)
            else:
                width=min(max_width,max(2,width*2))
        else:
            result=forward(block,cache)
        committed=block[:good]
        output.extend(committed)
        seq.extend(committed)
        if index is not None:
            index.extend(committed)
        cache=result.past_key_values
        next_id=int(result.logits[0,-1].argmax())
        if output[-1] in eos:
            break
    torch.cuda.synchronize(device)
    elapsed=time.perf_counter()-start
    return output,dict(seconds=elapsed,tokens=len(output),target_calls=calls,accepted=accepted,proposed=proposed)

def correct(text,answer):
    # Strict short-answer scoring; no substring credit.
    norm=lambda x: re.sub(r"[.!?]+$","",x.strip().lower()).strip()
    return norm(text)==norm(answer)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--train-tokens",type=int,default=256)
    p.add_argument("--max-width",type=int,default=64)
    p.add_argument("--mode",choices=["combined","local","ngram"],default="combined")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--output",default="v16-fast-eval50.json")
    a=p.parse_args()
    if not (1<=a.limit<=50 and min(a.tokens,a.train_tokens,a.max_width)>0):
        p.error("positive lengths and limit 1..50 required")
    device=torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)
    def encode(text):
        return tokenizer(text,return_tensors="pt").input_ids.to(device)
    def prompt(q):
        if tokenizer.chat_template:
            try:
                return tokenizer.apply_chat_template([{"role":"user","content":q+" Answer with only the answer, no explanation."}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            except TypeError:
                pass
        return "Question: "+q+"\nAnswer:"
    drafter=Drafter()
    for i,q in enumerate(TRAIN,1):
        ids=encode(q)
        tokens,_=generate(model,ids,a.train_tokens,eos)
        drafter.observe(ids[0].tolist()+tokens)
        print(f"Training {i}/{len(TRAIN)}",flush=True)
    rows=[]
    started=time.monotonic()
    def save():
        n=len(rows)
        base=sum(r["baseline"]["seconds"] for r in rows)
        spec=sum(r["v16"]["seconds"] for r in rows)
        exact=all(r["exact"] for r in rows)
        summary=dict(completed=n,expected=a.limit,all_exact=exact,
            baseline_accuracy=sum(r["baseline_correct"] for r in rows)/n,
            v16_accuracy=sum(r["v16_correct"] for r in rows)/n,
            regressions=sum(r["baseline_correct"] and not r["v16_correct"] for r in rows),
            speedup=base/spec,eligible_for_speedup_claim=exact and n==a.limit,
            baseline_tps=sum(r["baseline"]["tokens"] for r in rows)/base,
            v16_tps=sum(r["v16"]["tokens"] for r in rows)/spec)
        report=dict(config=vars(a),summary=summary,rows=rows)
        path=Path(a.output)
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(report,indent=2))
        os.replace(tmp,path)
        return summary
    for i,(category,q,answer) in enumerate(cases()[:a.limit],1):
        ids=encode(prompt(q))
        # Warm up both paths once; alternate timed order.
        if i==1:
            generate(model,ids,min(4,a.tokens),eos)
            generate(model,ids,min(4,a.tokens),eos,drafter,a.max_width,a.mode)
        def baseline(): return generate(model,ids,a.tokens,eos)
        def speculative(): return generate(model,ids,a.tokens,eos,drafter,a.max_width,a.mode)
        if i%2:
            b,bm=baseline()
            v,vm=speculative()
        else:
            v,vm=speculative()
            b,bm=baseline()
        bt=tokenizer.decode(b,skip_special_tokens=True)
        vt=tokenizer.decode(v,skip_special_tokens=True)
        rows.append(dict(category=category,question=q,answer=answer,baseline_text=bt,v16_text=vt,
            baseline_ids=b,v16_ids=v,exact=b==v,baseline_correct=correct(bt,answer),v16_correct=correct(vt,answer),baseline=bm,v16=vm))
        summary=save()
        eta=(time.monotonic()-started)*(a.limit-i)/i
        print(f"[GPU {a.gpu}] {i}/{a.limit} {category} exact={b==v} accuracy={summary['v16_accuracy']:.1%} speedup={summary['speedup']:.3f}x ETA={eta:.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if not summary["all_exact"] or summary["regressions"]:
        raise SystemExit(2)

if __name__=="__main__":
    main()
