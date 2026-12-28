"""Qwen V15 experimental exact speculative decoding benchmark.

Uses a trained online n-gram drafter and transactional hybrid cache snapshots.
No assumptions about KV-only rollback. Compare every output with cached greedy.
"""
import argparse
import copy
import json
import statistics
import time
from collections import defaultdict, Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROMPTS = [
    "Artificial intelligence is", "Quantum computing provides",
    "The capital of Austria is", "The future of robotics",
    "Python is a programming language", "The European Union was established",
]
TRAIN = [
    "Explain artificial intelligence in simple terms.",
    "Describe the principles of quantum computing.",
    "Write an introduction to robotics.",
    "Explain the Python programming language.",
    "Describe the history of Europe.",
    "Explain how machine learning models are trained.",
    "Write a short article about science and technology.",
    "Describe the geography of Austria.",
]

class Drafter:
    def __init__(self):
        self.table = defaultdict(Counter)
    def observe(self, seq):
        for i in range(1, len(seq)):
            for n in range(1, min(8, i)+1):
                self.table[tuple(seq[i-n:i])][seq[i]] += 1
    def propose(self, seq, width):
        seq = list(seq)
        out = []
        for _ in range(width):
            for n in range(min(8,len(seq)),2,-1):
                c = self.table.get(tuple(seq[-n:]))
                if c:
                    token, count = c.most_common(1)[0]
                    if count >= 2 and count / sum(c.values()) >= 0.85:
                        out.append(token)
                        seq.append(token)
                        break
            else:
                break
        return out

@torch.inference_mode()
def run(model, ids, count, drafter=None, width=4):
    device = ids.device
    seq = ids[0].tolist()
    generated = []
    calls = accepted = proposed = 0
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    def forward(tokens, cache=None):
        nonlocal calls
        calls += 1
        return model(input_ids=torch.tensor([tokens], device=device),
                     past_key_values=cache, use_cache=True)
    state = forward(seq)
    cache = state.past_key_values
    next_id = int(state.logits[0,-1].argmax())
    while len(generated) < count:
        remaining = count - len(generated)
        # The first token is already known exactly; draft only its successors.
        draft = drafter.propose(seq+[next_id], min(width-1, remaining-1)) if drafter else []
        # Prefer exact prompt-local repeated spans over weak global guesses.
        if drafter and remaining > 1:
            history = seq + [next_id]
            for n in range(min(12, len(history)-1), 3, -1):
                matches = [i for i in range(len(history)-n) if history[i:i+n] == history[-n:]]
                if matches:
                    i = matches[-1] + n
                    local = history[i:min(i+width-1,i+remaining-1,len(history))]
                    if local:
                        draft = local
                        break
        block = [next_id]+draft
        proposed += len(draft)
        if len(block)==1:
            result = forward(block, cache)
            good = 1
        else:
            # Snapshot all hybrid state, including recurrent and convolution state.
            trial = copy.deepcopy(cache)
            result = forward(block, trial)
            predicted = result.logits[0,:-1].argmax(-1).tolist()
            good = 1
            for guess, truth in zip(draft,predicted):
                if guess != truth:
                    break
                good += 1
            accepted += good-1
            if good != len(block):
                # Replay only the accepted prefix on the untouched original cache.
                result = forward(block[:good], cache)
        cache = result.past_key_values
        next_id = int(result.logits[0,-1].argmax())
        seq.extend(block[:good])
        generated.extend(block[:good])
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-start
    return generated, dict(tokens_per_second=count/elapsed, seconds=elapsed,
                           target_calls=calls, accepted=accepted, proposed=proposed)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--train-tokens",type=int,default=256)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--widths",type=int,nargs="+",default=[2,4,8])
    p.add_argument("--output",default="qwen-v15-report.json")
    a=p.parse_args()
    if min(a.tokens,a.train_tokens,a.repeats,*a.widths)<1:
        p.error("positive lengths, widths and repeats required")
    device=torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})", flush=True)
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    def encode(s):
        return tokenizer(s,return_tensors="pt").input_ids.to(device)
    drafter=Drafter()
    total = len(TRAIN)*a.train_tokens + len(PROMPTS)*(a.tokens + len([1]+a.widths)*(min(8,a.tokens)+a.repeats*a.tokens))
    done = 0
    started = time.monotonic()
    def progress(label, tokens=0):
        nonlocal done
        done += tokens
        elapsed = time.monotonic()-started
        eta = elapsed*(total-done)/done if done else None
        remaining = time.strftime("%H:%M:%S", time.gmtime(eta)) if eta is not None else "estimating"
        print(f"[GPU {a.gpu}] {done/total:6.2%} | {label} | elapsed={elapsed:.1f}s | ETA={remaining}", flush=True)
    progress("Training started")
    for ti, prompt in enumerate(TRAIN, 1):
        ids=encode(prompt)
        tokens,_=run(model,ids,a.train_tokens)
        drafter.observe(ids[0].tolist()+tokens)
        progress(f"Training {ti}/{len(TRAIN)}", a.train_tokens)
    rows=[]
    for pi, prompt in enumerate(PROMPTS, 1):
        ids=encode(prompt)
        reference,_=run(model,ids,a.tokens)
        progress(f"Prompt {pi}/{len(PROMPTS)} reference", a.tokens)
        for width in [1]+a.widths:
            run(model,ids,min(8,a.tokens),drafter if width>1 else None,width)
            progress(f"Prompt {pi}/{len(PROMPTS)} width={width} warmup", min(8,a.tokens))
            for repeat in range(a.repeats):
                output,metrics=run(model,ids,a.tokens,drafter if width>1 else None,width)
                exact=output==reference
                progress(f"Prompt {pi}/{len(PROMPTS)} width={width} repeat={repeat+1}/{a.repeats} | {metrics['tokens_per_second']:.2f} t/s | exact={exact}", a.tokens)
                rows.append(dict(prompt=prompt,width=width,repeat=repeat,exact=exact,**metrics))
                if not exact:
                    with open(a.output,"w") as f: json.dump(rows,f,indent=2)
                    print(f"Exactness failure: {prompt}, width={width}, first mismatch={next((i for i,(x,y) in enumerate(zip(output,reference)) if x!=y),None)}", flush=True)
    baseline=statistics.median(r["tokens_per_second"] for r in rows if r["width"]==1)
    summary={}
    for width in sorted(set(r["width"] for r in rows)):
        group=[r for r in rows if r["width"]==width]
        speed=statistics.median(r["tokens_per_second"] for r in group)
        summary[width]=dict(tokens_per_second=speed,speedup=speed/baseline,
            all_exact=all(r["exact"] for r in group),
            eligible_for_speedup_claim=all(r["exact"] for r in group),
            acceptance=sum(r["accepted"] for r in group)/max(1,sum(r["proposed"] for r in group)),
            mean_target_calls=statistics.mean(r["target_calls"] for r in group))
    report=dict(config=vars(a),summary=summary,rows=rows)
    with open(a.output,"w") as f: json.dump(report,f,indent=2)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
