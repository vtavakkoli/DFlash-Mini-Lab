"""V19: reliability-gated transactional speculation for Qwen hybrid caches.

No target weight changes. Every timed output is audited against cached greedy.
Legacy is the V18/V15-compatible fixed-width reference; realistic suites stop
at EOS. Numerical agreement of multi-token and single-token forwards is
empirical, not guaranteed (particularly in reduced precision).
"""
import argparse
import copy
import json
import math
import time
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path


class RepeatIndex:
    """Indexed suffix search, preferring the nearest match with enough history.

    Older matching occurrences can supply longer observed continuations than
    the immediately preceding repetition; target verification remains mandatory.
    """
    def __init__(self, seq):
        self.seq = []
        self.ends = {}
        self.extend(seq)

    def extend(self, tokens):
        for token in tokens:
            self.seq.append(token)
            end = len(self.seq)
            for n in range(4, min(12, end) + 1):
                key = tuple(self.seq[-n:])
                self.ends.setdefault(key, []).append(end)

    def propose(self, nxt, k):
        tail = self.seq[-11:] + [nxt]
        for n in range(min(12, len(tail)), 3, -1):
            ends = self.ends.get(tuple(tail[-n:]))
            if ends:
                # The known next token is also observed. Prefer the
                # nearest occurrence supplying k tokens, or the longest
                # available observed continuation if none supplies k.
                i = bisect_right(ends, len(self.seq) + 1 - k)
                end = ends[i - 1] if i else ends[0]
                draft = self.seq[end:end + k]
                if len(draft) < k:
                    draft.append(nxt)
                return draft
        return []


@dataclass(frozen=True)
class GateConfig:
    width: int = 128          # Total block including the already known token
    probe_width: int = 8
    min_draft: int = 2
    min_gain: float = 1.05
    cooldown: int = 8
    max_cooldown: int = 128
    warmup_greedy: int = 2
    source: str = "combined"

    def __post_init__(self):
        if not (self.width >= 1 and self.probe_width >= 2
                and self.min_draft >= 1 and math.isfinite(self.min_gain) and self.min_gain >= 1
                and 1 <= self.cooldown <= self.max_cooldown
                and self.warmup_greedy >= 1):
            raise ValueError("Invalid gate configuration")
        if self.source not in ("combined", "local", "ngram"):
            raise ValueError("Invalid source")


@dataclass
class SourceGate:
    """Online, per-prompt controller; no access to reference/evaluation answers."""
    config: GateConfig
    cap: int = 0
    strikes: int = 0
    retry_at: int = 0
    trials: int = 0
    gain_ema: float = 0.
    opened: bool = False

    def __post_init__(self):
        self.cap = self.probe_cap

    @property
    def probe_cap(self):
        return min(self.config.width - 1,
                   max(self.config.min_draft, self.config.probe_width - 1))

    def ready(self, position):
        return position >= self.retry_at

    def observe(self, size, accepted, seconds, greedy_cost, position):
        """Use actual transaction latency, including failed verification/replay."""
        gain = (1 + accepted) * greedy_cost / max(seconds, 1e-12)
        self.gain_ema = gain if not self.trials else .75 * self.gain_ema + .25 * gain
        self.trials += 1
        profitable = accepted > 0 and gain >= self.config.min_gain
        if not profitable:
            self.strikes += 1
            wait = min(self.config.max_cooldown,
                       self.config.cooldown * 2 ** min(self.strikes - 1, 16))
            self.retry_at = position + wait
            self.cap = self.probe_cap
            self.opened = False
        else:
            self.strikes = 0
            self.retry_at = position
            self.opened = True
            if accepted == size:
                # Geometric ramp; retain the learned cap when the candidate
                # is shorter than it. Do not penalize short available spans.
                self.cap = min(self.config.width - 1, max(self.cap, size * 2))
            else:
                self.cap = min(self.config.width - 1,
                               max(self.config.min_draft, min(self.cap, accepted + 1)))
        return gain, profitable


def source_metrics():
    return dict(proposed=0, accepted=0, blocks=0, replays=0,
                seconds=0., draft_seconds=0., profitable=0, cooldowns=0,
                gate_skips=0, queries=0, full_blocks=0, probes=0,
                estimated_saved_seconds=0., max_draft=0)


def decode_tokens(prompt, limit, eos, drafter, config, forward,
                  snapshot=copy.deepcopy, clock=time.perf_counter):
    """Pure control loop, independently testable with a mutating hybrid cache.

    forward(tokens, cache, verify) -> (new_cache, argmax_ids).
    With verify=False only the last position is returned; with verify=True
    all positions are returned. The first proposed-block token is already
    known from the preceding target forward.
    """
    started = clock()
    seq = list(prompt)
    if not seq or limit < 1:
        raise ValueError("Nonempty prompt and positive limit required")
    wants_local = drafter is not None and config.source in ("combined", "local")
    wants_ngram = drafter is not None and config.source in ("combined", "ngram")
    index = RepeatIndex(seq) if wants_local and config.width > 1 else None
    gates = {name: SourceGate(config) for name in ("local", "ngram")}
    sources = {name: source_metrics() for name in gates}
    enabled = {"local": index is not None, "ngram": wants_ngram}
    output = []
    calls = greedy_steps = no_candidate_steps = cooldown_steps = 0
    greedy_cost = None

    def target(tokens, cache=None, verify=False):
        nonlocal calls
        calls += 1
        return forward(tokens, cache, verify)

    cache, predicted = target(seq)
    nxt = predicted[-1]
    while len(output) < limit:
        if nxt in eos:
            output.append(nxt)
            break
        position = len(output)
        k = min(config.width - 1, limit - position - 1)
        started_step = clock()
        source, draft = None, []
        if position >= config.warmup_greedy and k >= config.min_draft:
            attempted = False
            # Like V15, prefer local repetitions; don't run the global
            # n-gram lookup at all when a usable local candidate exists.
            for name in ("local", "ngram"):
                if not enabled[name]:
                    continue
                gate, metrics = gates[name], sources[name]
                if not gate.ready(position):
                    metrics["gate_skips"] += 1
                    continue
                attempted = True
                metrics["queries"] += 1
                t = clock()
                cap = min(k, gate.cap)
                if name == "local":
                    candidate = index.propose(nxt, cap)
                else:
                    # Drafter reads at most its last 8 context tokens.
                    candidate = drafter.propose(seq[-7:] + [nxt], cap)
                metrics["draft_seconds"] += clock() - t
                # Never verify beyond a proposed EOS in realistic suites.
                candidate = candidate[:cap]
                for j, token in enumerate(candidate):
                    if token in eos:
                        candidate = candidate[:j + 1]
                        break
                if len(candidate) >= config.min_draft:
                    source, draft = name, candidate
                    break
            if source is None:
                if attempted:
                    no_candidate_steps += 1
                elif any(enabled.values()):
                    cooldown_steps += 1

        block = [nxt] + draft
        good = 1
        if draft:
            gate, metrics = gates[source], sources[source]
            metrics["blocks"] += 1
            metrics["proposed"] += len(draft)
            metrics["max_draft"] = max(metrics["max_draft"], len(draft))
            metrics["probes"] += int(not gate.opened)
            # Snapshot ALL hybrid state. Rejected trial state is never reused.
            trial_cache, predicted = target(block, snapshot(cache), True)
            for guess, truth in zip(draft, predicted[:-1]):
                if guess != truth:
                    break
                good += 1
            if good < len(block):
                metrics["replays"] += 1
                cache, predicted = target(block[:good], cache)
            else:
                metrics["full_blocks"] += 1
                cache = trial_cache
            metrics["accepted"] += good - 1
        else:
            greedy_started = clock()
            cache, predicted = target(block, cache)
            single_token_cost = clock() - greedy_started
            greedy_steps += 1

        committed = block[:good]
        output.extend(committed)
        seq.extend(committed)
        if index is not None:
            index.extend(committed)
        nxt = predicted[-1]
        elapsed = clock() - started_step
        if draft:
            # Warm-up ensures a measured single-token cost exists. Subsequent
            # greedy steps refresh it as context length changes.
            gate, metrics = gates[source], sources[source]
            _, profitable = gate.observe(len(draft), good - 1, elapsed,
                                            greedy_cost, len(output))
            metrics["seconds"] += elapsed
            metrics["profitable"] += int(profitable)
            metrics["cooldowns"] += int(not profitable)
            metrics["estimated_saved_seconds"] += good * greedy_cost - elapsed
        else:
            greedy_cost = (single_token_cost if greedy_cost is None
                           else .9 * greedy_cost + .1 * single_token_cost)
        if output[-1] in eos:
            break

    return output, dict(
        seconds=clock() - started, tokens=len(output), target_calls=calls,
        proposed=sum(m["proposed"] for m in sources.values()),
        accepted=sum(m["accepted"] for m in sources.values()),
        greedy_steps=greedy_steps, cooldown_steps=cooldown_steps,
        no_candidate_steps=no_candidate_steps, sources=sources,
        gates={name: dict(cap=g.cap, strikes=g.strikes, trials=g.trials,
                          retry_at=g.retry_at, gain_ema=g.gain_ema,
                          opened=g.opened) for name, g in gates.items()})


def decode_v19(model, ids, limit, eos, drafter, config):
    import torch

    device = ids.device

    def forward(tokens, cache, verify):
        state = model(input_ids=torch.tensor([tokens], device=device),
                      past_key_values=cache, use_cache=True)
        if verify:
            predicted = state.logits[0].argmax(-1).tolist()
        else:
            predicted = [int(state.logits[0, -1].argmax())]
        return state.past_key_values, predicted

    with torch.inference_mode():
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        output, metrics = decode_tokens(ids[0].tolist(), limit, eos,
                                         drafter, config, forward)
        torch.cuda.synchronize(device)
        metrics["seconds"] = time.perf_counter() - started
    return output, metrics


def first_mismatch(reference, candidate):
    for i, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected != actual:
            return dict(offset=i, expected=expected, actual=actual)
    if len(reference) != len(candidate):
        i = min(len(reference), len(candidate))
        return dict(offset=i,
                    expected=reference[i] if i < len(reference) else None,
                    actual=candidate[i] if i < len(candidate) else None)
    return None


def summarize(rows, methods, expected, suite):
    summary = {}
    base_seconds = sum(r["baseline"]["seconds"] for r in rows)
    base_tokens = sum(r["baseline"]["tokens"] for r in rows)
    for name in methods:
        group = [r[name] for r in rows]
        seconds = sum(m["seconds"] for m in group)
        tokens = sum(m["tokens"] for m in group)
        accepted = sum(m["accepted"] for m in group)
        proposed = sum(m["proposed"] for m in group)
        exact = all(r[name + "_exact"] for r in rows)
        regressions = sum(bool(r["baseline_correct"] and not r[name + "_correct"]) for r in rows)
        sources = {}
        for source in ("local", "ngram"):
            keys = {k for m in group for k in m["sources"][source]}
            sources[source] = {
                k: (max(m["sources"][source].get(k, 0) for m in group)
                    if k == "max_draft" else sum(m["sources"][source].get(k, 0) for m in group))
                for k in sorted(keys)}
        summary[name] = dict(completed=len(rows), expected=expected,
            all_exact=exact, speedup=base_seconds / seconds,
            baseline_tps=base_tokens / base_seconds, tps=tokens / seconds,
            accepted=accepted, proposed=proposed, acceptance=accepted / max(1, proposed),
            target_calls=sum(m["target_calls"] for m in group),
            baseline_target_calls=sum(r["baseline"]["target_calls"] for r in rows),
            baseline_accuracy=sum(r["baseline_correct"] for r in rows) / len(rows) if suite == "fast" else None,
            accuracy=sum(r[name + "_correct"] for r in rows) / len(rows) if suite == "fast" else None,
            regressions=regressions,
            eligible_for_speedup_claim=exact and not regressions and accepted > 0
                and base_seconds > seconds and len(rows) == expected,
            sources=sources)
        if name == "v19":
            summary[name].update({k: sum(m[k] for m in group)
                                  for k in ("greedy_steps", "cooldown_steps", "no_candidate_steps")})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--suite", choices=["legacy", "legacy-eos", "fast", "generation", "long"], default="legacy")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--train-tokens", type=int, default=1024)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--probe-width", type=int, default=8)
    p.add_argument("--min-draft", type=int, default=2)
    p.add_argument("--min-gain", type=float, default=1.05)
    p.add_argument("--cooldown", type=int, default=8)
    p.add_argument("--max-cooldown", type=int, default=128)
    p.add_argument("--warmup-greedy", type=int, default=2)
    p.add_argument("--source", choices=["combined", "local", "ngram"], default="combined")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--compare-adaptive", action="store_true", help="Also time V18 adaptive")
    p.add_argument("--skip-legacy", action="store_true", help="Only compare V19 to greedy (and optionally V18 adaptive)")
    p.add_argument("--output", default="v19.json")
    a = p.parse_args()
    if min(a.tokens, a.train_tokens, a.limit, a.repeats) < 1 or a.gpu < 0:
        p.error("positive lengths/repeats and nonnegative GPU required")
    try:
        config = GateConfig(**{k: vars(a)[k] for k in GateConfig.__dataclass_fields__})
    except ValueError as exc:
        p.error(str(exc))

    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter, PROMPTS, TRAIN, run as v15_run
    from experiments.qwen.run_qwen_v16 import cases, correct
    from experiments.qwen.run_qwen_v17 import suite as v17_suite
    from experiments.qwen.run_qwen_v18 import decode as v18_decode

    device = torch.device("cuda", a.gpu)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(device).eval()
    e = model.generation_config.eos_token_id
    eos = set(e if isinstance(e, list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    if a.suite == "legacy":
        eos = set()

    def encode(q, chat=False):
        if chat and tok.chat_template:
            q = tok.apply_chat_template(
                [{"role": "user", "content": q + (" Answer with only the answer, no explanation." if a.suite == "fast" else "")}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(q, return_tensors="pt", add_special_tokens=not chat).input_ids.to(device)

    metadata = dict(torch_version=torch.__version__, transformers_version=transformers.__version__,
                    gpu_name=torch.cuda.get_device_name(device), cuda_version=torch.version.cuda,
                    eos_ids=sorted(eos), model_revision=getattr(model.config, "_commit_hash", None))
    drafter = Drafter()
    training_start = time.monotonic()
    for i, q in enumerate(TRAIN, 1):
        ids = encode(q)
        y, _ = v15_run(model, ids, a.train_tokens)
        drafter.observe(ids[0].tolist() + y)
        elapsed = time.monotonic() - training_start
        print(f"[GPU {a.gpu}] Training {i}/{len(TRAIN)} elapsed={elapsed:.0f}s ETA={elapsed*(len(TRAIN)-i)/i:.0f}s", flush=True)
    metadata["training_seconds"] = time.monotonic() - training_start

    legacy_suite = a.suite in ("legacy", "legacy-eos")
    tasks = ([("legacy", q, None) for q in PROMPTS] if legacy_suite else
             cases() if a.suite == "fast" else v17_suite(a.suite))[:a.limit]
    methods = ([] if a.skip_legacy else ["legacy"]) + (["adaptive"] if a.compare_adaptive else []) + ["v19"]
    rows = []
    expected = len(tasks) * a.repeats
    started = time.monotonic()

    def run(name, ids, count):
        if name == "v19":
            return decode_v19(model, ids, count, eos, drafter, config)
        return v18_decode(model, ids, count, eos,
                          None if name == "baseline" else drafter, a.width, name)

    def save():
        summary = summarize(rows, methods, expected, a.suite)
        path = Path(a.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(dict(config=vars(a), environment=metadata,
                                       summary=summary, rows=rows), indent=2))
        tmp.replace(path)
        return summary

    for i, (category, q, answer) in enumerate(tasks):
        ids = encode(q, not legacy_suite)
        for rep in range(a.repeats):
            order = ["baseline"] + methods
            shift = (i + rep) % len(order)
            order = order[shift:] + order[:shift]
            if i == 0 and rep == 0:
                for name in order:
                    run(name, ids, min(8, a.tokens))
            row = dict(question=q, category=category, answer=answer, repeat=rep, order=order)
            for name in order:
                y, metrics = run(name, ids, a.tokens)
                row[name] = metrics
                row[name + "_ids"] = y
                row[name + "_text"] = tok.decode(y, skip_special_tokens=True)
                row[name + "_correct"] = correct(row[name + "_text"], answer) if answer is not None else None
            for name in methods:
                mismatch = first_mismatch(row["baseline_ids"], row[name + "_ids"])
                row[name + "_exact"] = mismatch is None
                row[name + "_mismatch"] = mismatch
                if mismatch:
                    print(f"EXACTNESS FAILURE {name} case={i+1} repeat={rep+1} {mismatch}", flush=True)
            rows.append(row)
            summary = save()
            n = len(rows)
            scores = " ".join(f"{name}={summary[name]['speedup']:.3f}x exact={row[name+'_exact']}" for name in methods)
            v = summary["v19"]
            print(f"[GPU {a.gpu}] {a.suite} {n}/{expected} ({n/expected:.1%}) {scores} "
                  f"accepted={v['accepted']}/{v['proposed']} cooldown_steps={v['cooldown_steps']} "
                  f"ETA={(time.monotonic()-started)*(expected-n)/n:.0f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if any(not x["all_exact"] or x["regressions"] for x in summary.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
