"""V17 neural block drafter + transactional verification.
Independent synthetic teacher corpus; three evaluation suites; raw token audits.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from experiments.qwen.run_qwen_v15 import Drafter
from experiments.qwen.run_qwen_v16 import Index, cases, correct, generate as greedy

TOPICS = ["ocean currents","solar cells","database indexes","forest ecology","public transport","computer networks","volcanoes","music theory","water purification","robot sensors"]
TASKS = ["Explain {} to a beginner.","Write a Python example related to {}.","Describe three practical applications of {}.","Compare two approaches to {}.","Write a short fictional story involving {}."]
def suite(name):
    if name=="fast": return cases()
    topics=["wind turbines","distributed consensus","coral reefs","optical fibers","urban planning","cryptography","glaciers","soil chemistry","satellite navigation","medical imaging"]
    tasks=["Explain {} with examples.","Describe the main challenges of {}.","Write a structured tutorial about {}.","Compare advantages and disadvantages of {}.","Write a detailed educational article about {}."]
    return [("generation",t.format(x)+(" Include several sections and concrete examples." if name=="long" else ""),None) for x in topics for t in tasks]

class Neural(nn.Module):
    def __init__(self,vocab,context=32,dim=256,horizon=8):
        super().__init__()
        self.context=context
        self.horizon=horizon
        self.emb=nn.Embedding(vocab,dim)
        self.pos=nn.Parameter(torch.zeros(context,dim))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0,batch_first=True),2)
        self.offset=nn.Parameter(torch.randn(horizon,dim)*.02)
        self.head=nn.Linear(dim,vocab,bias=False)
        self.head.weight=self.emb.weight
        nn.init.normal_(self.emb.weight, mean=0., std=.02)
    def forward(self,x):
        h=self.encoder(self.emb(x)+self.pos)[ :,-1]
        return self.head(h[:,None,:]+self.offset)
    @torch.inference_mode()
    def propose(self,seq,k,threshold):
        x=([0]*self.context+seq)[-self.context:]
        logits=self(torch.tensor([x],device=self.pos.device))[0,:min(k,self.horizon)]
        probs,ids=logits.softmax(-1).max(-1)
        out=[]
        for p,t in zip(probs.tolist(),ids.tolist()):
            if p<threshold: break
            out.append(t)
        return out

@torch.inference_mode()
def speculate(model,ids,limit,eos,net,ngram,a):
    device=ids.device
    torch.cuda.synchronize(device)
    start=time.perf_counter()
    seq=ids[0].tolist()
    idx=Index(seq)
    out=[]
    calls=accepted=proposed=blocks=0
    sources={x:{"proposed":0,"accepted":0,"blocks":0} for x in ["local","ngram","neural"]}
    width=min(8,a.width)
    cooldown=0
    def forward(tokens,cache=None):
        nonlocal calls
        calls+=1
        return model(input_ids=torch.tensor([tokens],device=device),past_key_values=cache,use_cache=True)
    state=forward(seq)
    cache=state.past_key_values
    nxt=int(state.logits[0,-1].argmax())
    while len(out)<limit:
        if nxt in eos:
            out.append(nxt)
            break
        k=min(width-1,limit-len(out)-1)
        draft=[]
        source=None
        if cooldown:
            cooldown-=1
        elif k>0:
            candidates=[]
            if a.mode in ("combined","local"):
                candidates.append(("local",idx.propose(nxt,k)))
            if a.mode in ("combined","ngram"):
                candidates.append(("ngram",ngram.propose(seq+[nxt],k)))
            if a.mode in ("combined","neural") and not any(len(d)>=2 for _,d in candidates):
                candidates.append(("neural",net.propose(seq+[nxt],k,a.confidence)))
            if candidates:
                source,draft=max(candidates,key=lambda item:len(item[1])*(sources[item[0]]["accepted"]+4)/(sources[item[0]]["proposed"]+8))
        block=[nxt]+draft
        for j,t in enumerate(block):
            if t in eos:
                block=block[:j+1]
                break
        good=1
        if len(block)>1:
            blocks+=1
            proposed+=len(block)-1
            sources[source]["blocks"]+=1
            sources[source]["proposed"]+=len(block)-1
            result=forward(block,copy.deepcopy(cache))
            for guess,truth in zip(block[1:],result.logits[0,:-1].argmax(-1).tolist()):
                if guess!=truth: break
                good+=1
            accepted+=good-1
            sources[source]["accepted"]+=good-1
            if good<len(block):
                result=forward(block[:good],cache)
                width=max(2,width//2)
                if good==1: cooldown=4
            else:
                width=min(a.width,width*2)
        else:
            result=forward(block,cache)
        committed=block[:good]
        out.extend(committed)
        seq.extend(committed)
        idx.extend(committed)
        cache=result.past_key_values
        nxt=int(result.logits[0,-1].argmax())
        if out[-1] in eos: break
    torch.cuda.synchronize(device)
    return out,dict(seconds=time.perf_counter()-start,tokens=len(out),target_calls=calls,accepted=accepted,proposed=proposed,blocks=blocks,sources=sources)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--suite",choices=["fast","generation","long"],default="fast")
    p.add_argument("--mode",choices=["combined","neural","local","ngram"],default="combined")
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--tokens",type=int,default=256)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--confidence",type=float,default=.15)
    p.add_argument("--teacher-tokens",type=int,default=100000)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--checkpoint",default="v17-neural.pt")
    p.add_argument("--train",action="store_true")
    p.add_argument("--output",default="v17-report.json")
    a=p.parse_args()
    if not 1<=a.limit<=50 or min(a.tokens,a.width,a.teacher_tokens,a.steps,a.batch)<1 or not 0<=a.confidence<=1: p.error("invalid configuration")
    torch.manual_seed(17050)
    rng=random.Random(17050)
    device=torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None: eos.add(tok.eos_token_id)
    def encode(q,short=False):
        if tok.chat_template:
            q=tok.apply_chat_template([{"role":"user","content":q+(" Answer with only the answer, no explanation." if short else "")}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            return tok(q,return_tensors="pt",add_special_tokens=False).input_ids.to(device)
        return tok("Question: "+q+"\nAnswer:",return_tensors="pt").input_ids.to(device)
    vocab=model.get_output_embeddings().weight.shape[0]
    net=Neural(vocab).to(device)
    ngram=Drafter()
    path=Path(a.checkpoint)
    if a.train:
        trajectories=[]
        count=0
        start=time.monotonic()
        # Diverse deterministic synthetic prompts; no evaluation questions used.
        for i in range(max(50,a.teacher_tokens//16)):
            q=TASKS[i%len(TASKS)].format(TOPICS[(i//len(TASKS))%len(TOPICS)])+f" Focus on example number {i+1}."
            ids=encode(q)
            y,_=greedy(model,ids,min(512,a.teacher_tokens-count),eos)
            seq=ids[0].tolist()+y
            trajectories.append(seq)
            count+=len(y)
            print(f"Teacher {count}/{a.teacher_tokens} tokens elapsed={time.monotonic()-start:.0f}s",flush=True)
            if count>=a.teacher_tokens: break
        examples=[(j,k) for j,s in enumerate(trajectories) for k in range(32,len(s)-7)]
        if not examples: raise RuntimeError("No training windows")
        print(f'Training windows={len(examples)} teacher_tokens={count}',flush=True)
        opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
        net.train()
        for step in range(a.steps):
            pairs=rng.choices(examples,k=a.batch)
            x=torch.tensor([trajectories[j][k-32:k] for j,k in pairs],device=device)
            y=torch.tensor([trajectories[j][k:k+8] for j,k in pairs],device=device)
            opt.zero_grad(set_to_none=True)
            logits=net(x)
            loss=nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none").reshape(-1,8)
            weights=torch.arange(1,9,device=device).float().reciprocal()
            loss=(loss*weights).sum()/ (a.batch*weights.sum())
            if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if step%50==0 or step==a.steps-1: print(f"Train {step+1}/{a.steps} loss={loss.item():.4f}",flush=True)
        torch.save(dict(model=a.model,dtype=a.dtype,vocab=vocab,weights=net.state_dict(),trajectories=trajectories,teacher_tokens=count),path)
    else:
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck["model"]!=a.model or ck["vocab"]!=vocab: raise ValueError("Checkpoint model mismatch")
        net.load_state_dict(ck["weights"])
        trajectories=ck["trajectories"]
    net.eval()
    for seq in trajectories: ngram.observe(seq)
    rows=[]
    start=time.monotonic()
    for i,(category,q,answer) in enumerate(suite(a.suite)[:a.limit],1):
        ids=encode(q,a.suite=="fast")
        def b(): return greedy(model,ids,a.tokens,eos)
        def v(): return speculate(model,ids,a.tokens,eos,net,ngram,a)
        if i==1:
            greedy(model,ids,min(8,a.tokens),eos)
            speculate(model,ids,min(8,a.tokens),eos,net,ngram,a)
        if i%2: (bi,bm),(vi,vm)=b(),v()
        else: (vi,vm),(bi,bm)=v(),b()
        bt,vt=tok.decode(bi,skip_special_tokens=True),tok.decode(vi,skip_special_tokens=True)
        rows.append(dict(question=q,category=category,answer=answer,baseline_text=bt,v17_text=vt,baseline_ids=bi,v17_ids=vi,exact=bi==vi,baseline_correct=correct(bt,answer) if answer is not None else None,v17_correct=correct(vt,answer) if answer is not None else None,baseline=bm,v17=vm))
        bs=sum(r["baseline"]["seconds"] for r in rows)
        vs=sum(r["v17"]["seconds"] for r in rows)
        prop=sum(r["v17"]["proposed"] for r in rows)
        acc=sum(r["v17"]["accepted"] for r in rows)
        exact=all(r["exact"] for r in rows)
        summary=dict(completed=i,all_exact=exact,speedup=bs/vs,baseline_tps=sum(r["baseline"]["tokens"] for r in rows)/bs,v17_tps=sum(r["v17"]["tokens"] for r in rows)/vs,proposed=prop,accepted=acc,acceptance=acc/max(1,prop),eligible_for_speculative_speedup_claim=exact and i==a.limit and acc>0 and bs>vs,baseline_accuracy=sum(r["baseline_correct"] for r in rows)/i if a.suite=="fast" else None,v17_accuracy=sum(r["v17_correct"] for r in rows)/i if a.suite=="fast" else None,regressions=sum(bool(r["baseline_correct"] and not r["v17_correct"]) for r in rows))
        pathout=Path(a.output)
        tmp=pathout.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(config=vars(a),summary=summary,rows=rows),indent=2))
        tmp.replace(pathout)
        print(f"{i}/{a.limit} exact={bi==vi} accepted={acc}/{prop} speedup={bs/vs:.3f}x ETA={(time.monotonic()-start)*(a.limit-i)/i:.0f}s",flush=True)
    print(json.dumps(summary,indent=2))
    if not summary["all_exact"] or summary["regressions"]: raise SystemExit(2)

if __name__=="__main__": main()
