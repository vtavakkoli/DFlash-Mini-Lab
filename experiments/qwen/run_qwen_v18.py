"""V18: matched V15 reference, statistical cost-aware speculation and accuracy audit."""
import argparse
import copy
import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.qwen.run_qwen_v15 import Drafter, PROMPTS, TRAIN, run as v15_run
from experiments.qwen.run_qwen_v16 import Index, cases, correct
from experiments.qwen.run_qwen_v17 import suite as v17_suite

@torch.inference_mode()
def decode(model, ids, limit, eos, drafter=None, width=128, policy="adaptive"):
    device=ids.device
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    seq=ids[0].tolist()
    index=Index(seq) if drafter is not None and policy=="adaptive" else None
    output=[]
    calls=0
    sources={s:dict(proposed=0,accepted=0,blocks=0,replays=0,seconds=0.,draft_seconds=0.) for s in ("local","ngram")}
    greedy_cost=.02
    costs={}
    history={}
    def forward(tokens,cache=None):
        nonlocal calls
        calls+=1
        return model(input_ids=torch.tensor([tokens],device=device),past_key_values=cache,use_cache=True)
    state=forward(seq)
    cache=state.past_key_values
    nxt=int(state.logits[0,-1].argmax())
    while len(output)<limit:
        if nxt in eos:
            output.append(nxt)
            break
        k=min(width-1,limit-len(output)-1)
        source=None
        draft=[]
        if drafter is not None and k>0:
            h=seq+[nxt]
            t=time.perf_counter()
            ng=drafter.propose(h,k)
            sources["ngram"]["draft_seconds"]+=time.perf_counter()-t
            t=time.perf_counter()
            if index is not None:
                local=index.propose(nxt,k)
            else:
                local=[]
                for n in range(min(12,len(h)-1),3,-1):
                    matches=[i for i in range(len(h)-n) if h[i:i+n]==h[-n:]]
                    if matches:
                        j=matches[-1]+n
                        local=h[j:j+k]
                        if local: break
            sources["local"]["draft_seconds"]+=time.perf_counter()-t
            if policy=="legacy":
                source,draft=("local",local) if local else ("ngram",ng)
            else:
                candidates=[]
                for name,proposal in (("ngram",ng),("local",local)):
                    for size in sorted(set(min(len(proposal),x) for x in (2,4,8,16,32,64,128,k))):
                        if size<2: continue
                        key=(name,size.bit_length())
                        trials,full,accepted=history.get(key,(0,0,0))
                        # Prior permits exploration; observed committed prefix and measured
                        # transaction latency replace the prior as samples accumulate.
                        expected=(accepted+2*size*(.65 if name=="ngram" else .45))/(trials+2)
                        expected=min(size,expected)
                        cost=costs.get(key,greedy_cost*(1.4+.015*size))
                        score=(1+expected)*greedy_cost/max(cost,1e-9)
                        if score>1.05:
                            candidates.append((score,name,proposal[:size]))
                if candidates:
                    _,source,draft=max(candidates,key=lambda x:x[0])
        block=[nxt]+draft
        for j,t in enumerate(block):
            if t in eos:
                block=block[:j+1]
                break
        good=1
        t=time.perf_counter()
        if len(block)>1:
            m=sources[source]
            size=len(block)-1
            m["proposed"]+=size
            m["blocks"]+=1
            result=forward(block,copy.deepcopy(cache))
            for guess,truth in zip(block[1:],result.logits[0,:-1].argmax(-1).tolist()):
                if guess!=truth: break
                good+=1
            m["accepted"]+=good-1
            if good<len(block):
                m["replays"]+=1
                result=forward(block[:good],cache)
        else:
            result=forward(block,cache)
        nxt=int(result.logits[0,-1].argmax())
        elapsed=time.perf_counter()-t
        if len(block)>1:
            m["seconds"]+=elapsed
            key=(source,size.bit_length())
            trials,full,acc=history.get(key,(0,0,0))
            history[key]=(trials+1,full+int(good==len(block)),acc+good-1)
            costs[key]=.8*costs.get(key,elapsed)+.2*elapsed
        else:
            greedy_cost=.9*greedy_cost+.1*elapsed
        committed=block[:good]
        output.extend(committed)
        seq.extend(committed)
        if index is not None: index.extend(committed)
        cache=result.past_key_values
        if output[-1] in eos: break
    torch.cuda.synchronize(device)
    return output,dict(seconds=time.perf_counter()-start,tokens=len(output),target_calls=calls,
        proposed=sum(m["proposed"] for m in sources.values()),accepted=sum(m["accepted"] for m in sources.values()),sources=sources)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--suite",choices=["legacy","fast","generation","long"],default="legacy")
    p.add_argument("--tokens",type=int,default=256)
    p.add_argument("--train-tokens",type=int,default=1024)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--output",default="v18.json")
    a=p.parse_args()
    if min(a.tokens,a.train_tokens,a.width,a.limit,a.repeats)<1: p.error("positive arguments required")
    device=torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None: eos.add(tok.eos_token_id)
    if a.suite=="legacy": eos=set()
    def encode(q,chat=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([{"role":"user","content":q+(" Answer with only the answer, no explanation." if a.suite=="fast" else "")}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(q,return_tensors="pt",add_special_tokens=not chat).input_ids.to(device)
    drafter=Drafter()
    for i,q in enumerate(TRAIN,1):
        ids=encode(q)
        y,_=v15_run(model,ids,a.train_tokens)
        drafter.observe(ids[0].tolist()+y)
        print(f"Training {i}/{len(TRAIN)}",flush=True)
    tasks=([("legacy",q,None) for q in PROMPTS] if a.suite=="legacy" else cases() if a.suite=="fast" else v17_suite(a.suite))[:a.limit]
    rows=[]
    started=time.monotonic()
    def save():
        summary={}
        for name in ("legacy","adaptive"):
            bs=sum(r["baseline"]["seconds"] for r in rows)
            vs=sum(r[name]["seconds"] for r in rows)
            acc=sum(r[name]["accepted"] for r in rows)
            prop=sum(r[name]["proposed"] for r in rows)
            exact=all(r[name+"_exact"] for r in rows)
            summary[name]=dict(completed=len(rows),all_exact=exact,speedup=bs/vs,
                baseline_tps=sum(r["baseline"]["tokens"] for r in rows)/bs,
                tps=sum(r[name]["tokens"] for r in rows)/vs,accepted=acc,proposed=prop,
                acceptance=acc/max(1,prop),target_calls=sum(r[name]["target_calls"] for r in rows),
                baseline_target_calls=sum(r["baseline"]["target_calls"] for r in rows),
                baseline_accuracy=sum(r["baseline_correct"] for r in rows)/len(rows) if a.suite=="fast" else None,
                accuracy=sum(r[name+"_correct"] for r in rows)/len(rows) if a.suite=="fast" else None,
                regressions=sum(bool(r["baseline_correct"] and not r[name+"_correct"]) for r in rows),
                eligible_for_speedup_claim=exact and acc>0 and bs>vs and len(rows)==len(tasks)*a.repeats,
                sources={s:{k:sum(r[name]["sources"][s][k] for r in rows) for k in ("proposed","accepted","blocks","replays","seconds","draft_seconds")} for s in ("local","ngram")})
        path=Path(a.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(config=vars(a),summary=summary,rows=rows),indent=2))
        tmp.replace(path)
        return summary
    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,a.suite!="legacy")
        for rep in range(a.repeats):
            order=["baseline","legacy","adaptive"]
            shift=(i+rep)%3
            order=order[shift:]+order[:shift]
            if i==0 and rep==0:
                for name in order:
                    decode(model,ids,min(8,a.tokens),eos,None if name=="baseline" else drafter,a.width,name)
            outputs={}
            row=dict(question=q,category=category,answer=answer,repeat=rep)
            for name in order:
                y,m=decode(model,ids,a.tokens,eos,None if name=="baseline" else drafter,a.width,name)
                outputs[name]=y
                row[name]=m
                row[name+"_ids"]=y
                row[name+"_text"]=tok.decode(y,skip_special_tokens=True)
                row[name+"_correct"]=correct(row[name+"_text"],answer) if answer is not None else None
            for name in ("legacy","adaptive"): row[name+"_exact"]=outputs[name]==outputs["baseline"]
            rows.append(row)
            summary=save()
            n=len(rows)
            total=len(tasks)*a.repeats
            print(f"{n}/{total} legacy={summary['legacy']['speedup']:.3f}x adaptive={summary['adaptive']['speedup']:.3f}x exact={row['legacy_exact']}/{row['adaptive_exact']} ETA={(time.monotonic()-started)*(total-n)/n:.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not x["all_exact"] or x["regressions"] for x in summary.values()): raise SystemExit(2)

if __name__=="__main__": main()
