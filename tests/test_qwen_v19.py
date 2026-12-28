"""CPU-only control/cache tests; no torch, model downloads, or GPU required."""
import copy
import unittest

from experiments.qwen.run_qwen_v19 import (GateConfig, RepeatIndex, SourceGate, decode_tokens,
                          first_mismatch, summarize)


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now


class Model:
    """Fake recurrent cache mutates in place, like hybrid target state.

    Cache includes full history and recurrent checksum. Output depends on
    accepted state; contamination from a rejected token changes later output.
    """
    def __init__(self, clock, periodic=False):
        self.clock = clock
        self.periodic = periodic
        self.replays = 0

    def next(self, state):
        if self.periodic:
            return state["history"][-1] % 8 + 1
        return state["checksum"] % 97 + 1

    def __call__(self, tokens, cache, verify):
        self.clock.now += 1. if len(tokens) == 1 else 1.5 + .01 * len(tokens)
        state = cache if cache is not None else {"history": [], "checksum": 0}
        ids = []
        for t in tokens:
            state["history"].append(t)
            state["checksum"] = (state["checksum"] * 31 + t) % 997
            ids.append(self.next(state))
        return state, ids if verify else ids[-1:]


class BadDrafter:
    def propose(self, seq, k):
        return [999] * k


class PartialDrafter:
    # First successor is correct for the periodic fake target, then wrong.
    def propose(self, seq, k):
        return ([seq[-1] % 8 + 1] + [999] * k)[:k]


class EmptyDrafter:
    def propose(self, seq, k):
        return []


def simulate(config, drafter, limit=200, eos=(), periodic=False, prompt=(1, 2, 3, 4)):
    clock = Clock()
    model = Model(clock, periodic)

    def snapshot(cache):
        clock.now += .1
        return copy.deepcopy(cache)

    return decode_tokens(prompt, limit, set(eos), drafter, config, model,
                         snapshot=snapshot, clock=clock)


class GateTest(unittest.TestCase):
    def test_geometric_ramp_and_partial_shrink(self):
        gate = SourceGate(GateConfig(width=65, probe_width=5))
        self.assertEqual(gate.cap, 4)
        gain, profitable = gate.observe(4, 4, 2., 1., 5)
        self.assertTrue(profitable)
        self.assertEqual(gain, 2.5)
        self.assertEqual(gate.cap, 8)
        gate.observe(8, 8, 2., 1., 14)
        self.assertEqual(gate.cap, 16)
        gate.observe(16, 5, 2., 1., 20)
        self.assertEqual(gate.cap, 6)

    def test_backoff_capped_and_recovery(self):
        gate = SourceGate(GateConfig(cooldown=4, max_cooldown=16))
        for end, delay in [(10, 4), (20, 8), (40, 16), (60, 16)]:
            gate.observe(7, 0, 3., 1., end)
            self.assertFalse(gate.ready(end + delay - 1))
            self.assertTrue(gate.ready(end + delay))
        gate.observe(7, 7, 2., 1., 84)
        self.assertTrue(gate.ready(84))
        self.assertEqual(gate.strikes, 0)
        self.assertTrue(gate.opened)

    def test_reject_even_if_acceptance_nonzero_but_slow(self):
        gate = SourceGate(GateConfig())
        _, profitable = gate.observe(7, 3, 5., 1., 4)
        self.assertFalse(profitable)
        self.assertFalse(gate.ready(5))

    def test_invalid_config(self):
        for kwargs in ({"width": 0}, {"cooldown": 0}, {"max_cooldown": 1},
                       {"min_gain": float("nan")}, {"warmup_greedy": 0}):
            with self.assertRaises(ValueError):
                GateConfig(**kwargs)


class DecoderTest(unittest.TestCase):
    def test_bad_draft_exact_with_mutating_cache(self):
        base, bm = simulate(GateConfig(width=1), None)
        out, m = simulate(GateConfig(source="ngram"), BadDrafter())
        self.assertEqual(base, out)
        self.assertEqual(m["accepted"], 0)
        self.assertGreater(m["sources"]["ngram"]["replays"], 0)
        self.assertLess(m["sources"]["ngram"]["blocks"], 10)
        self.assertGreater(m["cooldown_steps"], 100)
        self.assertEqual(m["target_calls"], bm["target_calls"] + m["sources"]["ngram"]["replays"])

    def test_partial_rejection_replays_only_verified_prefix(self):
        base, _ = simulate(GateConfig(width=1), None, periodic=True)
        out, m = simulate(GateConfig(source="ngram"), PartialDrafter(), periodic=True)
        self.assertEqual(out, base)
        self.assertGreater(m["accepted"], 0)
        self.assertGreater(m["sources"]["ngram"]["replays"], 0)

    def test_repeated_stream_uses_wide_local_blocks(self):
        base, bm = simulate(GateConfig(width=1), None, limit=512, periodic=True)
        out, m = simulate(GateConfig(width=128), EmptyDrafter(), limit=512, periodic=True)
        self.assertEqual(out, base)
        self.assertGreater(m["accepted"], 400)
        self.assertGreaterEqual(m["sources"]["local"]["max_draft"], 64)
        self.assertLess(m["target_calls"], bm["target_calls"] // 3)
        self.assertGreater(bm["seconds"] / m["seconds"], 2)

    def test_eos_and_short_budget(self):
        for limit in (1, 2, 3, 8, 100):
            base, _ = simulate(GateConfig(width=1), None, limit=limit, eos=(7,), periodic=True)
            out, m = simulate(GateConfig(), BadDrafter(), limit=limit, eos=(7,), periodic=True)
            self.assertEqual(out, base)
            self.assertLessEqual(len(out), limit)
            if 7 in out:
                self.assertEqual(out[-1], 7)
            self.assertLessEqual(m["accepted"], m["proposed"])

    def test_eos_inside_verified_block(self):
        prompt = tuple(range(1, 9)) * 4 + (1, 2)
        out, m = simulate(GateConfig(warmup_greedy=1), EmptyDrafter(),
                          limit=100, eos=(8,), periodic=True, prompt=prompt)
        self.assertEqual(out, [3, 4, 5, 6, 7, 8])
        self.assertGreater(m["accepted"], 0)

    def test_width_one_disables_all_queries(self):
        base, _ = simulate(GateConfig(width=1), None)
        out, m = simulate(GateConfig(width=1), BadDrafter())
        self.assertEqual(out, base)
        self.assertEqual(m["proposed"], 0)
        self.assertEqual(m["sources"]["ngram"]["queries"], 0)

    def test_no_candidate_no_replay(self):
        base, bm = simulate(GateConfig(width=1), None)
        out, m = simulate(GateConfig(source="ngram"), EmptyDrafter())
        self.assertEqual(base, out)
        self.assertEqual(m["target_calls"], bm["target_calls"])
        self.assertEqual(m["proposed"], 0)

    def test_index_matches_brute_force_long_span_search(self):
        import random
        rng = random.Random(19)
        seq = []
        idx = RepeatIndex([])
        for _ in range(500):
            nxt = rng.randint(1, 3)
            h = seq + [nxt]
            expected = []
            for n in range(min(12, len(h)-1), 3, -1):
                matches = [i for i in range(len(h)-n) if h[i:i+n] == h[-n:]]
                if matches:
                    full = [i for i in matches if i+n+16 <= len(h)]
                    start = (full[-1] if full else matches[0]) + n
                    expected = h[start:start+16]
                    if expected:
                        break
            self.assertEqual(idx.propose(nxt, 16), expected)
            seq.append(nxt)
            idx.extend([nxt])

    def test_mismatch_diagnostics(self):
        self.assertIsNone(first_mismatch([1, 2], [1, 2]))
        self.assertEqual(first_mismatch([1, 2], [1, 3]), dict(offset=1, expected=2, actual=3))
        self.assertEqual(first_mismatch([1, 2], [1]), dict(offset=1, expected=2, actual=None))

    def test_summary_never_claims_partial_inexact_or_zero_acceptance(self):
        _, base = simulate(GateConfig(width=1), None, periodic=True)
        _, spec = simulate(GateConfig(), EmptyDrafter(), periodic=True)
        row = dict(baseline=base, v19=spec, v19_exact=True,
                   baseline_correct=True, v19_correct=True)
        self.assertTrue(summarize([row], ["v19"], 1, "fast")["v19"]["eligible_for_speedup_claim"])
        self.assertFalse(summarize([row], ["v19"], 2, "fast")["v19"]["eligible_for_speedup_claim"])
        row["v19_exact"] = False
        self.assertFalse(summarize([row], ["v19"], 1, "fast")["v19"]["eligible_for_speedup_claim"])
        row["v19_exact"] = True
        row["v19"]["accepted"] = 0
        self.assertFalse(summarize([row], ["v19"], 1, "fast")["v19"]["eligible_for_speedup_claim"])


if __name__ == "__main__":
    unittest.main()
