"""V20: reliability- and budget-gated speculative decoding for hybrid LMs.

Confidence is a block-level Wilson score used for control, not a calibrated
probability of future acceptance. Budget accounting uses measured greedy cost
and estimated reserves, not a hard wall-clock regret guarantee.
Every timed output is audited against cached greedy token IDs.
"""
import argparse
import ast
import copy
import inspect
import json
import math
import textwrap
import time
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from experiments.qwen.run_qwen_v19 import (GateConfig, RepeatIndex, decode_v19, first_mismatch,
                          source_metrics, summarize as summarize_v19)


@dataclass(frozen=True)
class Config:
    width: int = 128
    probe_width: int = 8
    min_draft: int = 3
    min_match: int = 6
    strong_match: int = 8
    confidence_z: float = 1.2815515655   # nominal one-sided 90% Wilson score
    min_reliability: float = .5
    min_observations: int = 3
    confidence_window: int = 12
    explore_width: int = 16
    min_gain: float = 1.05
    cooldown: int = 8
    max_cooldown: int = 128
    warmup_greedy: int = 2
    initial_budget: float = 4.
    refill: float = .015
    max_budget: float = 64.
    source: str = "combined"
    budget_gate: bool = True
    confidence_gate: bool = True
    evidence_gate: bool = True

    def __post_init__(self):
        finite = (self.confidence_z, self.min_reliability, self.min_gain,
                  self.initial_budget, self.refill, self.max_budget)
        if not (all(math.isfinite(x) for x in finite)
                and self.width >= 1 and self.probe_width >= 2
                and self.min_draft >= 1 and self.probe_width > self.min_draft
                and 4 <= self.min_match <= self.strong_match <= 12
                and self.confidence_z >= 0 and 0 <= self.min_reliability <= 1
                and 1 <= self.min_observations <= self.confidence_window
                and self.explore_width >= self.probe_width
                and self.min_gain >= 1 and 1 <= self.cooldown <= self.max_cooldown
                and self.warmup_greedy >= 1 and 0 <= self.initial_budget <= self.max_budget
                and self.refill >= 0 and self.max_budget >= 0
                and self.source in ("combined", "local", "ngram")):
            raise ValueError("Invalid V20 gate configuration")


def wilson_lower(successes, n, z):
    """One-sided Wilson score on binary *round* outcomes (not token trials)."""
    if not n:
        return 0.
    p = successes / n
    z2 = z*z
    return max(0., (p + z2/(2*n) - z*math.sqrt(p*(1-p)/n + z2/(4*n*n)))
               / (1 + z2/n))


class RoundGate:
    """Independent per-source, per-evidence state. Sliding window forgets old regimes."""
    def __init__(self, config, cold_cap=None):
        self.c = config
        self.cold_cap = min(config.width - 1,
                            config.probe_width - 1 if cold_cap is None else cold_cap)
        self.cap = self.cold_cap
        self.history = deque(maxlen=config.confidence_window)
        self.trials = self.strikes = self.retry_at = 0
        self.cost_ratio = None
        self.last_size = 0

    @property
    def confidence(self):
        return wilson_lower(sum(self.history), len(self.history), self.c.confidence_z)

    @property
    def certified(self):
        return (len(self.history) >= self.c.min_observations
                and self.confidence >= self.c.min_reliability)

    def ready(self, position):
        return position >= self.retry_at

    def allowed(self):
        if self.certified or not self.c.confidence_gate:
            return self.cap
        return min(self.cap, self.c.explore_width - 1)

    def reserve(self, size):
        # Estimated upper-cost cushion in greedy-token equivalents. This is
        # deliberately conservative but cannot bound arbitrary GPU latency.
        prior = 3.0 + .045*size
        observed = 0. if self.cost_ratio is None else self.cost_ratio * (
            1.25 + .015*max(0, size-self.last_size))
        return max(0., max(prior, observed) - 1.)

    def affordable(self, k, budget):
        """Largest admissible width, allowing a cheaper probe when credit is low."""
        lo, hi = 0, min(k, self.allowed())
        while lo < hi:
            mid = (lo+hi+1)//2
            if budget.allows(self.reserve(mid)):
                lo = mid
            else:
                hi = mid-1
        return lo if lo >= self.c.min_draft else 0

    def observe(self, size, accepted, elapsed, greedy_cost, position):
        ratio = elapsed/max(greedy_cost, 1e-12)
        profitable = accepted > 0 and (accepted+1)/max(ratio, 1e-12) >= self.c.min_gain
        self.history.append(int(profitable))
        self.trials += 1
        self.last_size = size
        self.cost_ratio = ratio if self.cost_ratio is None else .70*self.cost_ratio+.30*ratio
        if not profitable:
            self.strikes += 1
            wait = min(self.c.max_cooldown, self.c.cooldown * 2**min(16, self.strikes-1))
            self.retry_at = position + wait
            self.cap = self.cold_cap
        else:
            self.strikes = 0
            self.retry_at = position
            if accepted == size:
                self.cap = min(self.c.width-1, max(self.cap, size*2))
            else:
                self.cap = min(self.c.width-1,
                               max(self.c.min_draft, min(self.cap, accepted+1)))
        return profitable

    def report(self):
        return dict(trials=self.trials, window=len(self.history), successes=sum(self.history),
                    confidence_lower=self.confidence, certified=self.certified,
                    cap=self.cap, retry_at=self.retry_at, strikes=self.strikes)


class Budget:
    """A per-request credit ledger, measured in estimated greedy-token costs.

    Losses debit and gains credit the balance; ordinary greedy steps replenish
    it slowly. Predicted reserves prevent an attempt when credit is insufficient.
    Unexpected runtime cost can exceed a reserve; debt is reported, not hidden.
    """
    def __init__(self, config):
        self.c = config
        self.balance = config.initial_budget
        self.min_balance = self.balance
        self.gross_loss = self.gross_gain = self.net_saved = 0.
        self.overruns = 0
        self.max_debt = 0.
        self.refill_credits = self.discarded_credits = 0.

    def allows(self, reserve):
        return not self.c.budget_gate or self.balance >= reserve

    def _credit(self, delta):
        uncapped = self.balance+delta
        self.discarded_credits += max(0.,uncapped-self.c.max_budget)
        self.balance = min(self.c.max_budget,uncapped)

    def greedy(self):
        self.refill_credits += self.c.refill
        self._credit(self.c.refill)

    def settle(self, committed, elapsed, greedy_cost, reserve):
        saved = committed-elapsed/max(greedy_cost, 1e-12)
        self.net_saved += saved
        self.gross_gain += max(0., saved)
        self.gross_loss += max(0., -saved)
        self.overruns += int(-saved > reserve)
        self._credit(saved)
        self.min_balance = min(self.min_balance, self.balance)
        self.max_debt = max(self.max_debt, -self.balance)
        return saved

    def report(self):
        residual = self.balance-(self.c.initial_budget+self.refill_credits
                               +self.net_saved-self.discarded_credits)
        return dict(balance=self.balance, min_balance=self.min_balance,
                    gross_loss=self.gross_loss, gross_gain=self.gross_gain,
                    net_saved=self.net_saved, reserve_overruns=self.overruns,
                    max_debt=self.max_debt, initial=self.c.initial_budget,
                    refill_credits=self.refill_credits, discarded_credits=self.discarded_credits,
                    ledger_residual=residual)


@dataclass
class Candidate:
    tokens: list
    match: int
    agree: int
    samples: int

    def strong(self, c):
        return self.match >= c.strong_match and self.agree >= 2

    def plausible(self, c):
        # A long unique match may justify a budget-limited cold probe; weak
        # contexts need corroboration. Contradictory continuations are skipped.
        return (self.match >= c.min_match
                and (self.samples < 2 or self.agree*2 >= self.samples)
                and (self.match >= c.strong_match or self.agree >= 2))


class EvidenceIndex(RepeatIndex):
    def evidence(self, nxt, k, min_match, min_draft):
        tail = self.seq[-11:] + [nxt]
        nseq = len(self.seq)
        # Compare a short prefix against up to four previous occurrences,
        # excluding matches that do not have an observed continuation.
        def span(end, size):
            v = self.seq[end:end+size]
            if len(v) < size:
                v.append(nxt)
            return v
        for n in range(min(12, len(tail)), min_match-1, -1):
            ends = self.ends.get(tuple(tail[-n:]))
            if not ends:
                continue
            available = bisect_right(ends, nseq+1-min_draft)
            if not available:
                continue
            full = bisect_right(ends, nseq+1-k, hi=available)
            end = ends[full-1] if full else ends[0]
            tokens = span(end, k)
            check = min(3, len(tokens))
            recent = ends[max(0, available-4):available]
            points = list(dict.fromkeys([end]+recent))
            samples = agree = 0
            for other in points:
                if nseq+1-other >= check:
                    samples += 1
                    agree += int(span(other, check) == tokens[:check])
            return Candidate(tokens, n, agree, samples)
        return Candidate([], 0, 0, 0)


def metrics_template():
    return dict(source_metrics(), evidence_skips=0, budget_skips=0,
                confidence_probes=0, certified_blocks=0, snapshot_seconds=0.,
                verify_seconds=0., replay_seconds=0., shared_bytes=0,
                selective_snapshots=0, full_snapshots=0)


class Snapshotter:
    """Selective copying for *proven append-only* attention cache layers.

    All recurrent state and all unrecognized layer state are deep-copied.
    The memo shares only initialized keys/values of the exact approved class;
    no static/sliding/subclass cache is implicitly trusted.
    """
    def __init__(self, layer_type=None, cache_type=None, enabled=False, reason="full"):
        self.layer_type, self.cache_type = layer_type, cache_type
        self.enabled, self.reason = enabled, reason

    def clone(self, cache):
        memo = {}
        shared_bytes = 0
        if (self.enabled and type(cache) is self.cache_type
                and not getattr(cache, "offloading", False)):
            for layer in cache.layers:
                if type(layer) is not self.layer_type or not getattr(layer, "is_initialized", False):
                    continue
                for field in ("keys", "values"):
                    t = getattr(layer, field, None)
                    if t is not None and id(t) not in memo:
                        memo[id(t)] = t
                        shared_bytes += t.numel()*t.element_size()
        return copy.deepcopy(cache, memo), shared_bytes


def append_only_update(layer_type):
    """Check the installed implementation structurally; fail closed on changes."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(layer_type.update)))
        body = tree.body[0].body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        expected = ast.parse("""if not self.is_initialized:
    self.lazy_initialization(key_states, value_states)
self.keys = torch.cat([self.keys, key_states], dim=-2)
self.values = torch.cat([self.values, value_states], dim=-2)
return self.keys, self.values
""").body
        return [ast.dump(x) for x in body] == [ast.dump(x) for x in expected]
    except (OSError, TypeError, SyntaxError, AttributeError, IndexError):
        return False


def make_snapshotter(model, ids, mode):
    """Untimed GPU preflight: verify original state isolation and cloned-state equality."""
    if mode == "full":
        return Snapshotter(reason="full requested")
    import torch
    from transformers import cache_utils
    layer_type = getattr(cache_utils, "DynamicLayer", None)
    cache_type = getattr(cache_utils, "DynamicCache", None)
    model_type = getattr(model.config, "model_type", "")
    if (model_type not in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
            or layer_type is None or cache_type is None or not append_only_update(layer_type)):
        return Snapshotter(reason="model or append-only cache contract unsupported")

    def equal_value(a, b):
        if type(a) is not type(b):
            return False
        if torch.is_tensor(a):
            return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal_value(x,y) for x,y in zip(a,b))
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal_value(a[k],b[k]) for k in a)
        if isinstance(a, (str, bool, int, float, type(None), torch.device, torch.dtype)):
            return a == b
        # Unrecognized object state is not assumed to be equivalent.
        return False

    def equal_layers(a, b):
        return (type(a) is type(b) and len(a.layers)==len(b.layers)
                and all(type(x) is type(y) and equal_value(vars(x), vars(y))
                        for x,y in zip(a.layers,b.layers)))

    try:
        with torch.inference_mode():
            state = model(input_ids=ids, use_cache=True)
            cache = state.past_key_values
            if type(cache) is not cache_type or getattr(cache, "offloading", False):
                return Snapshotter(reason="unsupported cache instance or offloading")
            before = copy.deepcopy(cache)
            selective = Snapshotter(layer_type, cache_type, True, "append-only KV + GPU preflight")
            trial, shared = selective.clone(cache)
            if not shared:
                return Snapshotter(reason="no initialized append-only attention KV")
            nxt = state.logits[0,-1].argmax().reshape(1,1)
            block = torch.cat((nxt, ids[:,:min(3,ids.shape[1])]), dim=1)
            full_result = model(input_ids=block, past_key_values=copy.deepcopy(cache), use_cache=True)
            lite_result = model(input_ids=block, past_key_values=trial, use_cache=True)
            if (not equal_layers(cache,before)
                    or not equal_layers(full_result.past_key_values,lite_result.past_key_values)
                    or not torch.equal(full_result.logits,lite_result.logits)):
                return Snapshotter(reason="selective GPU isolation/equivalence preflight failed")
            torch.cuda.synchronize(ids.device)
            return selective
    except Exception as exc:
        # Only the untimed disposable preflight may fall back on an exception.
        # Failures in actual benchmark decoding are never concealed.
        return Snapshotter(reason=f"selective preflight unavailable: {type(exc).__name__}: {exc}")


def decode_tokens(prompt, limit, eos, drafter, config, forward,
                  snapshot=None, clock=time.perf_counter, neural=None):
    """V20 pure control loop; forward returns (cache, argmax IDs).

    Optional V21 producer is an extension point. The V20 path is unchanged
    when neural is None. A proposal-only miss is charged to its budget.
    """
    started = clock()
    seq = list(prompt)
    if not seq or limit < 1:
        raise ValueError("Nonempty prompt and positive limit required")
    if snapshot is None:
        snapshot = Snapshotter().clone
    local = drafter is not None and config.source in ("combined","local") and config.width>config.min_draft
    ngram = drafter is not None and config.source in ("combined","ngram") and config.width>config.min_draft
    index = EvidenceIndex(seq) if local else None
    gates = {("local","strong"):RoundGate(config), ("local","weak"):RoundGate(config),
             ("ngram","weak"):RoundGate(config, min(config.probe_width-1,max(4,config.min_draft)))}
    budget = Budget(config)
    sources = {name:metrics_template() for name in ("local","ngram")}
    if neural is not None:
        gates[("latent","weak")] = RoundGate(config)
        sources["latent"] = dict(metrics_template(), estimator_skips=0,
                                 query_only_seconds=0., query_only=0,
                                 predicted_accepted=0., forced_probes=0)
    output = []
    calls = greedy_steps = no_candidate_steps = cooldown_steps = budget_steps = 0
    greedy_cost = None

    def target(tokens, cache=None, verify=False):
        nonlocal calls
        calls += 1
        return forward(tokens,cache,verify)

    cache, predicted = target(seq)
    nxt = predicted[-1]
    while len(output)<limit:
        if nxt in eos:
            output.append(nxt)
            break
        position = len(output)
        k = min(config.width-1,limit-position-1)
        step_start = clock()
        source, draft, gate, reserve = None, [], None, 0.
        if position >= config.warmup_greedy and k>=config.min_draft:
            attempted = blocked_budget = blocked_cooldown = False
            # A local strong match is preferred. Weak local and n-gram are
            # separate gates: a bad source/regime doesn't poison another.
            if local:
                m = sources["local"]
                ready = [g for (s,_),g in gates.items() if s=="local" and g.ready(position)]
                if not ready:
                    blocked_cooldown = True
                    m["gate_skips"] += 1
                elif not any(budget.allows(g.reserve(config.min_draft)) for g in ready):
                    blocked_budget = True
                    m["budget_skips"] += 1
                else:
                    attempted = True
                    m["queries"] += 1
                    t = clock()
                    cand = index.evidence(nxt,max(g.affordable(k,budget) for g in ready),
                                          config.min_match if config.evidence_gate else 4,
                                          config.min_draft)
                    m["draft_seconds"] += clock()-t
                    if cand.tokens:
                        g = gates[("local","strong" if cand.strong(config) else "weak")]
                        if config.evidence_gate and not cand.plausible(config):
                            m["evidence_skips"] += 1
                        elif not g.ready(position):
                            blocked_cooldown = True
                            m["gate_skips"] += 1
                        else:
                            cap = g.affordable(k,budget)
                            if not cap:
                                blocked_budget = True
                                m["budget_skips"] += 1
                            candidate = cand.tokens[:cap]
                            for j,token in enumerate(candidate):
                                if token in eos:
                                    candidate = candidate[:j+1]
                                    break
                            rs = g.reserve(len(candidate))
                            if len(candidate)>=config.min_draft:
                                if budget.allows(rs):
                                    source,draft,gate,reserve = "local",candidate,g,rs
                                else:
                                    blocked_budget = True
                                    m["budget_skips"] += 1
            if source is None and ngram:
                m = sources["ngram"]
                g = gates[("ngram","weak")]
                if not g.ready(position):
                    blocked_cooldown = True
                    m["gate_skips"] += 1
                elif not budget.allows(g.reserve(config.min_draft)):
                    blocked_budget = True
                    m["budget_skips"] += 1
                else:
                    attempted = True
                    m["queries"] += 1
                    t = clock()
                    cap = g.affordable(k,budget)
                    candidate = drafter.propose(seq[-7:]+[nxt],cap)[:cap] if cap else []
                    m["draft_seconds"] += clock()-t
                    for j,token in enumerate(candidate):
                        if token in eos:
                            candidate = candidate[:j+1]
                            break
                    rs = g.reserve(len(candidate))
                    if len(candidate)>=config.min_draft:
                        if budget.allows(rs):
                            source,draft,gate,reserve = "ngram",candidate,g,rs
                        else:
                            blocked_budget = True
                            m["budget_skips"] += 1
            if source is None and neural is not None:
                m = sources["latent"]
                g = gates[("latent","weak")]
                cap = g.affordable(min(k,neural.horizon),budget)
                if not g.ready(position) or not neural.ready(position):
                    blocked_cooldown = True
                    m["gate_skips"] += 1
                elif cap < config.min_draft or not budget.allows(
                        g.reserve(config.min_draft)+neural.query_reserve):
                    blocked_budget = True
                    m["budget_skips"] += 1
                else:
                    attempted = True
                    m["queries"] += 1
                    query_reserve = neural.query_reserve
                    t = clock()
                    proposal = neural.propose(nxt,cap,greedy_cost,g,position,eos,
                                              config.min_draft)
                    elapsed_query = clock()-t
                    m["draft_seconds"] += elapsed_query
                    candidate = proposal.tokens[:cap]
                    for j,token in enumerate(candidate):
                        if token in eos:
                            candidate = candidate[:j+1]
                            break
                    rs = max(g.reserve(len(candidate)), elapsed_query/max(greedy_cost,1e-12)
                             + g.reserve(config.min_draft))
                    if len(candidate)>=config.min_draft and budget.allows(rs):
                        source,draft,gate,reserve = "latent",candidate,g,rs
                        m["predicted_accepted"] += sum(proposal.survival[:len(candidate)])
                        m["forced_probes"] += int(proposal.forced)
                        neural.selected()
                    else:
                        m["query_only"] += 1
                        m["query_only_seconds"] += elapsed_query
                        m["estimator_skips"] += int(len(candidate)<config.min_draft)
                        if len(candidate)>=config.min_draft:
                            blocked_budget = True
                            m["budget_skips"] += 1
                        # No verification happened, so charge only the
                        # proposal cost (ordinary greedy output is separate).
                        saved = budget.settle(0,elapsed_query,greedy_cost,query_reserve)
                        m["estimated_saved_seconds"] += saved*greedy_cost
            if source is None:
                budget_steps += int(blocked_budget)
                cooldown_steps += int(blocked_cooldown)
                no_candidate_steps += int(attempted)

        block = [nxt]+draft
        good = 1
        if draft:
            m = sources[source]
            m["blocks"] += 1
            m["proposed"] += len(draft)
            m["max_draft"] = max(m["max_draft"],len(draft))
            m["probes"] += int(not gate.certified)
            m["confidence_probes"] += int(not gate.certified)
            m["certified_blocks"] += int(gate.certified)
            t = clock()
            trial, shared = snapshot(cache)
            m["snapshot_seconds"] += clock()-t
            m["shared_bytes"] += shared
            m["selective_snapshots"] += int(shared>0)
            m["full_snapshots"] += int(shared==0)
            t = clock()
            trial, predicted = target(block,trial,True)
            m["verify_seconds"] += clock()-t
            for guess,truth in zip(draft,predicted[:-1]):
                if guess!=truth:
                    break
                good += 1
            if good<len(block):
                m["replays"] += 1
                t = clock()
                cache,predicted = target(block[:good],cache)
                m["replay_seconds"] += clock()-t
            else:
                m["full_blocks"] += 1
                cache = trial
            # Release rejected trial references before future transactions.
            del trial
            m["accepted"] += good-1
        else:
            t = clock()
            cache,predicted = target(block,cache)
            single_cost = clock()-t
            greedy_steps += 1

        committed = block[:good]
        output.extend(committed)
        seq.extend(committed)
        if index is not None:
            index.extend(committed)
        nxt = predicted[-1]
        elapsed = clock()-step_start
        if draft:
            profitable = gate.observe(len(draft),good-1,elapsed,greedy_cost,len(output))
            m["seconds"] += elapsed
            m["profitable"] += int(profitable)
            m["cooldowns"] += int(not profitable)
            saved = budget.settle(good,elapsed,greedy_cost,reserve)
            m["estimated_saved_seconds"] += saved*greedy_cost
            if source=="latent":
                neural.observe(profitable, len(output))
        else:
            greedy_cost = single_cost if greedy_cost is None else .9*greedy_cost+.1*single_cost
            budget.greedy()
        if output[-1] in eos:
            break

    return output,dict(seconds=clock()-started,tokens=len(output),target_calls=calls,
        proposed=sum(m["proposed"] for m in sources.values()),
        accepted=sum(m["accepted"] for m in sources.values()),greedy_steps=greedy_steps,
        cooldown_steps=cooldown_steps,no_candidate_steps=no_candidate_steps,
        budget_steps=budget_steps,sources=sources,budget=budget.report(),
        gates={f"{s}_{r}":g.report() for (s,r),g in gates.items()})


def decode_v20(model,ids,limit,eos,drafter,config,snapshotter,profile_phases=False):
    import torch
    device = ids.device

    def forward(tokens,cache,verify):
        state = model(input_ids=torch.tensor([tokens],device=device),
                      past_key_values=cache,use_cache=True)
        predicted = (state.logits[0].argmax(-1).tolist() if verify
                     else [int(state.logits[0,-1].argmax())])
        return state.past_key_values,predicted

    def snapshot(cache):
        trial, shared = snapshotter.clone(cache)
        if profile_phases:
            # Optional synchronized measurement; changes timed execution and
            # is meant for diagnosis, not headline speedup comparisons.
            torch.cuda.synchronize(device)
        return trial, shared

    with torch.inference_mode():
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        output,metrics = decode_tokens(ids[0].tolist(),limit,eos,drafter,config,
                                       forward,snapshot)
        torch.cuda.synchronize(device)
        metrics["seconds"] = time.perf_counter()-started
    return output,metrics


def summarize(rows,methods,expected,suite):
    summary = summarize_v19(rows,methods,expected,suite)
    for name in methods:
        if not name.startswith("v20"):
            continue
        group = [r[name] for r in rows]
        s = summary[name]
        s.update({k:sum(m[k] for m in group) for k in
                  ("greedy_steps","cooldown_steps","no_candidate_steps","budget_steps")})
        s["budget"] = {k:(max(m["budget"][k] for m in group) if k=="max_debt"
                          else min(m["budget"][k] for m in group) if k=="min_balance"
                          else sum(m["budget"][k] for m in group))
                       for k in group[0]["budget"]}
        if "v19" in summary:
            s["speedup_vs_v19"] = s["speedup"]/summary["v19"]["speedup"]
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    p.add_argument("--suite",choices=["legacy","legacy-eos","fast","generation","long"],default="legacy")
    p.add_argument("--tokens",type=int,default=256)
    p.add_argument("--train-tokens",type=int,default=1024)
    for key,field in Config.__dataclass_fields__.items():
        if key=="source":
            p.add_argument("--source",choices=["combined","local","ngram"],default=field.default)
        elif isinstance(field.default,bool):
            p.add_argument("--"+key.replace("_","-"),action=argparse.BooleanOptionalAction,default=field.default)
        else:
            p.add_argument("--"+key.replace("_","-"),type=type(field.default),default=field.default)
    p.add_argument("--limit",type=int,default=50)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--snapshot-mode",choices=["auto","full"],default="auto")
    p.add_argument("--compare-full-snapshot",action="store_true",help="Also time V20 with full cache copies")
    p.add_argument("--profile-phases",action="store_true",help="Synchronize after snapshot for phase diagnosis; adds measurement overhead")
    p.add_argument("--compare-legacy",action="store_true")
    p.add_argument("--compare-adaptive",action="store_true")
    p.add_argument("--skip-v19",action="store_true")
    p.add_argument("--output",default="v20.json")
    a = p.parse_args()
    if min(a.tokens,a.train_tokens,a.limit,a.repeats)<1 or a.gpu<0:
        p.error("positive lengths/repeats and nonnegative GPU required")
    try:
        config = Config(**{k:vars(a)[k] for k in Config.__dataclass_fields__})
    except ValueError as exc:
        p.error(str(exc))

    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from experiments.qwen.run_qwen_v15 import Drafter,PROMPTS,TRAIN,run as v15_run
    from experiments.qwen.run_qwen_v16 import cases,correct
    from experiments.qwen.run_qwen_v17 import suite as v17_suite
    from experiments.qwen.run_qwen_v18 import decode as v18_decode

    device = torch.device("cuda",a.gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    print(f"[GPU {a.gpu}] Loading {a.model} ({a.dtype})",flush=True)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=getattr(torch,a.dtype)).to(device).eval()
    e=model.generation_config.eos_token_id
    eos=set(e if isinstance(e,list) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    if a.suite=="legacy":
        eos=set()

    def encode(q,chat=False):
        if chat and tok.chat_template:
            q=tok.apply_chat_template([{"role":"user","content":q+(" Answer with only the answer, no explanation." if a.suite=="fast" else "")}],
                                      tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok(q,return_tensors="pt",add_special_tokens=not chat).input_ids.to(device)

    legacy_suite=a.suite in ("legacy","legacy-eos")
    tasks=([("legacy",q,None) for q in PROMPTS] if legacy_suite else
           cases() if a.suite=="fast" else v17_suite(a.suite))[:a.limit]
    metadata=dict(torch_version=torch.__version__,transformers_version=transformers.__version__,
                  gpu_name=torch.cuda.get_device_name(device),cuda_version=torch.version.cuda,
                  eos_ids=sorted(eos),model_revision=getattr(model.config,"_commit_hash",None))
    first_ids=encode(tasks[0][1],not legacy_suite)
    t=time.monotonic()
    snapshotter=make_snapshotter(model,first_ids,a.snapshot_mode)
    metadata.update(snapshot_enabled=snapshotter.enabled,snapshot_reason=snapshotter.reason,
                    snapshot_preflight_seconds=time.monotonic()-t)
    print(f"[GPU {a.gpu}] Snapshot: {snapshotter.reason}",flush=True)
    full_snapshotter=Snapshotter()
    drafter=Drafter()
    training_start=time.monotonic()
    for i,q in enumerate(TRAIN,1):
        ids=encode(q)
        y,_=v15_run(model,ids,a.train_tokens)
        drafter.observe(ids[0].tolist()+y)
        elapsed=time.monotonic()-training_start
        print(f"[GPU {a.gpu}] Training {i}/{len(TRAIN)} elapsed={elapsed:.0f}s ETA={elapsed*(len(TRAIN)-i)/i:.0f}s",flush=True)
    metadata["training_seconds"]=time.monotonic()-training_start
    # Retain exactly V19 defaults, with only the matched maximum block width.
    v19_config=GateConfig(width=a.width)
    methods=(["legacy"] if a.compare_legacy else [])+(["adaptive"] if a.compare_adaptive else [])+([] if a.skip_v19 else ["v19"])+["v20"]
    if a.compare_full_snapshot:
        methods.append("v20_full")
    rows=[]
    expected=len(tasks)*a.repeats
    started=time.monotonic()

    def run(name,ids,count):
        if name=="v19":
            return decode_v19(model,ids,count,eos,drafter,v19_config)
        if name.startswith("v20"):
            return decode_v20(model,ids,count,eos,drafter,config,
                              snapshotter if name=="v20" else full_snapshotter,a.profile_phases)
        return v18_decode(model,ids,count,eos,None if name=="baseline" else drafter,a.width,name)

    def save():
        summary=summarize(rows,methods,expected,a.suite)
        if a.profile_phases:
            for name in methods:
                if name.startswith("v20"):
                    summary[name]["eligible_for_speedup_claim"]=False
        path=Path(a.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(dict(config=vars(a),environment=metadata,summary=summary,rows=rows),indent=2))
        tmp.replace(path)
        return summary

    for i,(category,q,answer) in enumerate(tasks):
        ids=encode(q,not legacy_suite)
        for rep in range(a.repeats):
            order=["baseline"]+methods
            shift=(i+rep)%len(order)
            order=order[shift:]+order[:shift]
            if i==0 and rep==0:
                for name in order:
                    run(name,ids,min(8,a.tokens))
            row=dict(question=q,category=category,answer=answer,repeat=rep,order=order)
            for name in order:
                y,m=run(name,ids,a.tokens)
                row[name]=m
                row[name+"_ids"]=y
                row[name+"_text"]=tok.decode(y,skip_special_tokens=True)
                row[name+"_correct"]=correct(row[name+"_text"],answer) if answer is not None else None
            for name in methods:
                mismatch=first_mismatch(row["baseline_ids"],row[name+"_ids"])
                row[name+"_exact"]=mismatch is None
                row[name+"_mismatch"]=mismatch
                if mismatch:
                    print(f"EXACTNESS FAILURE {name} case={i+1} repeat={rep+1} {mismatch}",flush=True)
            rows.append(row)
            summary=save()
            n=len(rows)
            scores=" ".join(f"{name}={summary[name]['speedup']:.3f}x exact={row[name+'_exact']}" for name in methods)
            v=summary["v20"]
            print(f"[GPU {a.gpu}] {a.suite} {n}/{expected} ({n/expected:.1%}) {scores} "
                  f"accepted={v['accepted']}/{v['proposed']} budget_steps={v['budget_steps']} "
                  f"ETA={(time.monotonic()-started)*(expected-n)/n:.0f}s",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if any(not s["all_exact"] or s["regressions"] for s in summary.values()):
        raise SystemExit(2)


if __name__=="__main__":
    main()
