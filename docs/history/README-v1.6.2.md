# Historical documentation — V1.6.2

Archived for reproducibility. Commands still use the repository root; the current research dashboard and release process supersede historical descriptions below.

<div align="center">

# DFlash Mini Lab

### Exact speculative decoding · Hybrid language models · Reproducible benchmarks

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb?style=flat-square)](../../LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

[Quick start](#zero-install-local-runners) · [V27.1 research validation](#v271-research-validation-extension-v272-runner) · [V27.1](#v271--v26-transactional-verification-with-long-horizon-prefix-survival) · [V27 Final](#v27--long-horizon-prefix-survival-speculative-decoding) · [V26 Scaling](#v26-scaling--performance-ceiling-and-independent-confirmation) · [V26](#v26--prefix-survival-speculative-decoding) · [V25](#v25--causal-spectral-multi-token-prediction) · [V24](#v24--verifier-aware-direct-spectral-speculation) · [V23.4](#v234--block-adaptive-sparse-spectral-computation) · [V23.1–V23.3](#v231v233--adaptive-spectral-codec-experiments) · [Qwen V23](#qwen-v23--jpeg-inspired-spectral-weight-compression) · [Qwen V22](#qwen-v22--cellular-neural-network-block-denoising) · [Qwen V21](#qwen-v21--variational-latent-block-denoising) · [Qwen V20](#qwen-v20--reliability-and-budget-gated-speculation) · [Qwen V19](#qwen-v19--reliability-gated-speculation) · [Qwen V15](#qwen-v15--experimental-gpu-track) · [Methods](#the-14-speculative-methods) · [Reproducibility](#benchmark-discipline) · [References](#references)

</div>

---

DFlash Mini Lab is an independent research laboratory for speculative decoding, exact greedy verification and hybrid-state inference. It contains two distinct experimental tracks:

| Track | Target model | Scope |
|---|---|---|
| **Canonical All-14** | [LFM2.5-350M-Base](https://huggingface.co/LiquidAI/LFM2.5-350M-Base) | 14 speculative mechanisms, CPU and GPU |
| **Experimental V15–V27** | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), 2B, 4B | Confidence-gated retrieval, variational, CeNN and spectral drafters, transactional hybrid-cache verification |

> [!IMPORTANT]
> This is an independent research project, not an official DFlash release. The canonical LFM dashboard and experimental Qwen results are separate benchmarks.

## V27.1 Research Validation Extension (V272 runner)

Retains V27.1's transactional V26 verifier and local retrieval rather than
replacing the architecture. **Implementation is not a GPU benchmark result.**
The earlier repetition-heavy legacy speedups are not general-purpose evidence.

| Experiment | Implementation |
|---|---|
| Independent EOS generation | 50 fixed prompts in ten task families, two repeats by default, normal EOS, exact sequential and HF greedy ID audit |
| Realistic long-form | 20 fixed prompts, up to 1024 generated tokens, reference-derived 8-gram repetition strata and EOS/length-limit reporting |
| Width 16/32 checkpoints | Existing recurrent-state kernel extended in preflight to 32, exhaustive accepted-prefix outcomes, hidden/continuation/cache checks, 1024 MiB default record budget and GPU-memory guard |
| Model scaling | Independent Qwen3.5 0.8B/2B/4B training/evaluation jobs on available allocated GPUs |
| Comparison | Fixed-width prompt lookup at 8 and 32, small Qwen 0.8B assistant for larger targets, raw and HF greedy, actual HF prompt-lookup/assistant attempts; stateful-model incompatibilities reported explicitly |
| Learned drafter | Same GRU prefix-survival model, frozen teacher vocabulary head, up to 32768 candidates, EOS-stopped diverse teacher bank, non-repetitive train/calibration windows, early-prefix margin loss, short/full horizon mixture |
| Ablations | Same controller for local-only, neural-only, hybrid, hybrid without checkpoints, and optional previous V27 checkpoint |
| Scientific confirmation | Frozen prompt hashes, raw IDs, paired cluster bootstrap, independent low-repetition/long-form and FastEval-50 gates, distinct-seed/snapshot audit |

The teacher bank uses versioned authored prompts and target-generated
continuations, not a claimed human-written benchmark. Supply an authorized
local document-grouped JSONL with `--natural-jsonl` for additional diversity.
The improved drafter is a hypothesis; its acceptance and end-to-end benefit
must be measured. Native HF assisted generation may be unsupported on Qwen's
stateful cache. In-repository lookup and assistant controls use the same
verified backend and do not represent external vLLM/EAGLE/DFlash results.
Width admission is empirical, not a universal proof of token equivalence.

### Run smoke, then scale

```bash
git pull --ff-only origin main
mkdir -p logs
OLD=logs/v27-pilot-20261227-221149/2b-seed2701-latent.pt
RUN=logs/v272-smoke-$(date +%Y%m%d-%H%M%S)
nohup env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-qcenn/bin/python -u run_qwen_v272_all.py \
  --stage smoke --models 2b --gpus auto --dtype float32 \
  --reference-checkpoint "$OLD" --allow-reference-dtype-transfer \
  --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v272_results.py '$RUN'"
```

Use `--stage pilot --models 0.8b 2b 4b` for 65,536 teacher tokens per
model and a short generation screen; pilot results are not confirmation.
Use `--stage full --models 0.8b 2b 4b --seeds 2701 2702 2703` for
262,144 teacher tokens per seed and the complete confirmation. Only run this
expensive stage after reviewing the pilot and quota. To evaluate the old 2B
checkpoint without retraining, use `--stage existing --models 2b` with
the old reference checkpoint and explicit dtype transfer if needed.
Use `--reuse 2b:2701=PATH` to skip an already compatible training job.
Offline mode requires all requested models in the local Hugging Face cache.
Request immutable model revisions with `--revision 2b=SHA` (40 hex
characters); old checkpoint comparisons still require matching provenance.

The checker independently reconstructs frozen suite coverage, EOS, exact
IDs and paired timing intervals; it does not infer a 2× claim from an
oracle, smoke, unsupported native baseline or repetitive text. For an
independent multi-seed claim, pass **all** run directories to the checker.
No external engine comparison or multi-hardware result is implied.
Large profiling/training/evaluation runs can take hours. The launcher
schedules only idle visible GPUs and keeps per-job progress logs.

## V27.1 — V26 transactional verification with long-horizon prefix survival

V27.1 is an **experimental recovery and ablation track**, not a new speed claim.
It restores V26's local committed-history retrieval, calibrated corpus n-gram
retrieval, hardware-cost controller, full-block transaction and reduced-replay
recurrent-state checkpoint path while loading the actual V27 long-horizon
predictor. Local retrieval has an independent 128-token block cap: the neural
horizon remains 16 or 32. Existing V26 and V27 runners keep their default
behavior.

- **Verification:** each width/backend must pass independent sequential
  token-ID, controlled rejection, boundary and continuation tests over all
  calibration contexts and prompts. All rejection positions are tested
  through width 9; longer widths use five sampled positions. Per-position
  maximum logit error, top-two gaps, ties, RMSE and argmax disagreements are
  archived. There is no global margin veto, no assertion that calibration
  proves exactness for every future input. Fully accepted screened blocks
  commit their own trial cache directly. Rejected full-block trials are
  discarded and their prefix is replayed with authoritative T=1 decisions.
  The original V26 prefix checkpoint, when supported and exhaustively screened
  at short widths, restores the exact tested prefix cache without target
  replay; unsupported or failed routes fall back to sequential execution.
- **Ablations:** local/corpus retrieval only, prefix-survival predictor only,
  hybrid, and hybrid with checkpointing disabled on pilot/legacy. No held-out
  reference token enters real proposals; reference continuations are used
  exclusively to audit outputs or construct clearly labelled oracle probes.
- **Matched precision:** BF16 and FP32 run identical frozen evaluation prompts
  and generation lengths, each with its own sequential reference and
  hardware profile. A BF16-trained predictor reused with FP32 requires
  explicit opt-in and is reported as a dtype transfer, not FP32 training.
- **Evidence:** full raw generated token IDs, target calls, source-level
  accepted tokens, screened commits, replay, checkpoint commits and costs,
  paired prompt-cluster intervals against both ordinary and HF greedy,
  FastEval-50 accuracy/regressions. Only complete independent generation
  confirmation (50 prompts, two or more repeats), matched FastEval-50,
  reduced target calls, nonzero screened commits, no backend/numerical
  failures, and both paired interval lower bounds above 1 are eligible for
  the single-checkpoint speed screen. For 2x, both lower bounds must be at
  least 2. Oracle and legacy speeds are diagnostic, not independent speed
  claims. Multi-seed and pinned-revision reproduction remain necessary
  before publication.

### LRZ: reuse the existing V27 pilot checkpoint, no retraining

```bash
git pull --ff-only origin main
PILOT=logs/v27-pilot-20261227-221149
CHECKPOINT="$PILOT/2b-seed2701-latent.pt"
RUN=logs/v271-smoke-$(date +%Y%m%d-%H%M%S)
mkdir -p logs
nohup env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-qcenn/bin/python -u run_qwen_v271_all.py \
  --stage smoke --gpus auto --dtypes bfloat16 float32 \
  --checkpoint "$CHECKPOINT" --allow-dtype-transfer \
  --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
```

If smoke passes, use `--stage screen` with a fresh RUN directory. The default
legacy screen uses 512 generated tokens; add `--legacy-tokens 2048` for the
long legacy workload. Use `--stage diagnostic` without a checkpoint for the
oracle-only verifier ceiling. After inspecting the screen, use
`--stage confirm` in another fresh directory with the same model/checkpoint
settings. There is no expensive training step in these stages.
For a true same-precision training comparison supply `--fp32-checkpoint`
with a compatible separately trained V27 checkpoint instead of the transfer.
The two precision workers occupy at most two idle allocated GPUs, never stop
other processes, and can queue on a single available GPU.

```bash
watch -n 15 ".venv-qcenn/bin/python check_qwen_v271_results.py '$RUN'"
tail -f "$RUN-launch.log" "$RUN"/bfloat16.log "$RUN"/float32.log
```

Smoke is a software correctness check, not a quality or speed result. A
width can fail on BF16 and pass on FP32; unadmitted widths are never used for
a screened block commit. The profile is deliberately conservative and can
take substantial time; use the progress logs. Where no route is screened,
do not train another predictor on that assumption: inspect the per-width
oracle and numerical diagnostics first.

## V27 — Long-Horizon Prefix-Survival Speculative Decoding

**Final planned research track; GPU performance validation pending.** V26
corrected BF16 measurements on NVIDIA A30 (3 prompts × 2 repeats × 64
tokens) gave exact perfect-future oracle speedups of 10.668× for Qwen 2B
and 10.286× for Qwen 4B at width 32. The 0.8B model did not pass the
fully exact perfect-oracle gate, and the learned 0.8B retest was only
1.022× against its optimized greedy control. These are not deployed
predictor speedups. At width 32, controlled contiguous prefix acceptance
of 26.2% produced 2.438× (2B) and 2.532× (4B), with roughly four accepted
draft tokens per round. Ordinary token agreement is not equivalent to
contiguous prefix acceptance.

| Priority | V27 implementation |
|---|---|
| V27.0 | BF16 reference argmax, full-logit error, top-two margin, cache continuation and corrupted-suffix probes; empirical margin guard and exact sequential control |
| V27.1 | Profile every target width 2–33 for horizon 32, select original/Triton per width, minimize replay partition cost via dynamic programming, audit replay internal and boundary IDs |
| V27.2 | 16/32-token draft horizons; a known anchor adds one target token, so 32 draft positions require width 33 (original backend only beyond Triton width 32) |
| V27.3 | Short-to-long curriculum (4→8→16→32), expected consecutive prefix objective, on-policy at-risk CE, teacher-logit and hidden-state distillation, separate gate and proposal hazard calibration |
| V27.4 | Qwen 2B pilot, 65,536 teacher tokens; one 32-horizon checkpoint evaluated with caps 16 and 32 |
| V27.5 | Width-specific hardware cost, empirical guard fallback cost, replay partition and proposal p90 latency, expected-saved-time selection, confidence-adaptive bypass |
| V27.6 | 262,144 teacher tokens per seed and model, gated by matched pilot evidence |
| V27.7 | FastEval-50, 16 disjoint pilot prompts, 50 new topic-balanced confirmation prompts × 2 repeats, three training seeds, original/HF greedy, prompt lookup and strict sequential verification |

The token bank stores hidden states and teacher top-k distributions once per
generated token, constructing overlapping windows in minibatches. It uses
the existing expanded V26 corpus (authored prompts and target-generated
continuations, optional authorized local JSONL), with literal V27
pilot/confirmation/calibration prompt filtering. Semantic overlap is not
guaranteed absent. Teacher collection stays in RAM; final checkpoints are
atomic, but interrupted teacher collection is not automatically resumable.
The native single-token kernel and last-logit-only projection are not used.

**Correctness discipline:** BF16 floating-point block execution need not
match sequential inference. Width calibration and observed margin thresholds
are empirical, not a mathematical error bound. Guard failures discard the
isolated trial and verify sequentially. Every replay partition must preserve
the proposed prefix and replay boundary; runtime backend failures are
recorded and disqualify performance claims. The strict mode uses the original
token-by-token path and is not a speculative acceleration claim. All actual
outputs are independently compared to original greedy IDs. Incomplete,
mismatching or oracle-only results cannot support a real speedup claim.
No replay-free checkpoint mode is claimed. HF assisted lookup/MTP may be
unsupported for the installed hybrid model; unsupported methods are reported
rather than replaced. Exact HF greedy is mandatory for admission/confirmation.

### GPU smoke test (reuse already cached models where available)

```bash
git pull origin main
mkdir -p logs
RUN=logs/v27-smoke-$(date +%Y%m%d-%H%M%S)
nohup env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-qcenn/bin/python -u run_qwen_v27_all.py \
  --stage smoke --models 0.8b --gpus auto --dtype bfloat16 \
  --min-headroom-gib 2 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v27_results.py '$RUN'"
```

Smoke uses 4,096 teacher tokens and two evaluation prompts. It is not a
quality or speed confirmation. If the checkpoint exists but evaluation
fails, use `run_qwen_v27.py --experiment eval --checkpoint PATH` with
matching model, horizon, seed and dtype to retest without training.

### Qwen 2B pilot

```bash
PILOT=logs/v27-pilot-$(date +%Y%m%d-%H%M%S)
nohup env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-qcenn/bin/python -u run_qwen_v27_all.py \
  --stage pilot --models 2b --gpus auto --dtype bfloat16 \
  --horizon 32 --caps 16 32 --teacher-tokens 65536 \
  --train-steps 2500 --finetune-steps 1000 --calibration-steps 400 \
  --min-headroom-gib 2 --output-dir "$PILOT" > "$PILOT-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v27_results.py '$PILOT'"
```

Oracle and training run concurrently, followed by pilot generation and
FastEval-50 on the shared checkpoint. The launcher uses idle visible GPUs,
per-GPU locks, and quota checks, not other users' active GPUs. Remove
`HF_HUB_OFFLINE=1` only if a model needs downloading and quota allows it.
For target-only diagnostics use `--stage diagnostic --models 0.8b 2b 4b`.
For a 4B pilot, use `--models 4b`. Use `--dry-run` to see tasks without GPUs.
Timing for all intermediate widths is deliberately more expensive than V26's
sparse width grid. The guard pass rate and replay costs are calibration
estimates; real replay/guard wall time and width usage are separately logged.

### Full independent confirmation (only after the pilot passes)

Choose one cap using the pilot, not the untouched confirmation suite. This
example uses cap 32; select 16 instead if that cap passed and is preferred.

```bash
RUN=logs/v27-full-$(date +%Y%m%d-%H%M%S)
nohup env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-qcenn/bin/python -u run_qwen_v27_all.py \
  --stage full --pilot-run "$PILOT" --models 2b --gpus auto \
  --dtype bfloat16 --horizon 32 --caps 32 --seeds 2701 2702 2703 \
  --teacher-tokens 262144 --train-steps 3000 --finetune-steps 1500 \
  --calibration-steps 500 --confirmation-repeats 2 \
  --min-headroom-gib 2 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v27_results.py '$RUN'"
```

The gate requires a complete exact 16-prompt pilot and 50-example accuracy
test, real guarded draft acceptances, no backend failures, a nonnegative
accuracy comparison, and acceleration versus original and HF greedy using
the same execution policy. The explicit `--override-pilot-gate` option is
for negative-control studies, not evidence that the gate passed. Full
confirmation uses unique checkpoints, matched corpus/training budgets and
execution policy, exact IDs, zero regressions, and paired topic-cluster
95% intervals above 1× against both greedy controls for each seed. The 2×
claim requires both lower bounds ≥2 for every seed. Pin immutable model
revisions with `--revision 2b=SHA` (actual 40-digit commit) for both stages;
unpinned runs are identified by the checker. A completed training or
evaluation job is not the same thing as successful acceleration.

**Validation status:** pure routing, replay, curriculum, DAG and evidence
gates are locally tested; target GPU numerical behavior and long-horizon
training must still be validated on the CUDA node. No achieved V27 speedup
or publication claim is made before that evidence exists.

## V26 Scaling — Performance Ceiling and Independent Confirmation

This is a **separate research track** using the existing V26 predictor, not
another architecture. Do not equate oracle performance with real speculative
decoding speed. The completed 0.8B screening run improved held-out prefix
length but did not demonstrate general-purpose 2× acceleration.

| Priority | Implementation |
|---|---|
| V26.1 | Actual perfect-future oracle; authoritative block verification, exact token audit, prefill and cache costs included |
| V26.2 | Qwen3.5-0.8B / 2B / 4B matched scaling, BF16 default; optional immutable target revisions |
| V26.3 | Controlled first mismatch at 0/25/50/75/100% prefix survival across widths 2/4/8/16/32; additive proposal-latency projection and optional measured delay |
| V26.4 | 262,144 teacher tokens per model/seed, 1,152 additional authored multilingual and genre-diverse prompts; optional authorized JSONL documents |
| V26.5 | Experimental native Triton single-token recurrent update, 48-token calibration exactness and ≥2% gain on every sampled point; opt-in only, original recurrent path by default |
| V26.6 | Matched cached greedy, prompt/history lookup, HF greedy, HF prompt lookup, compatible smaller assistant decoding and optional HF native MTP; unsupported or mismatching external methods recorded, never silently substituted |
| V26.7 | Independent FastEval-50 and 50-topic-balanced confirmation prompts × 2 repeats for each of three training seeds, checkpoint/corpus/accuracy gates, paired topic-cluster intervals |

### Stage 1: GPU smoke and oracle study

The oracle uses its **own frozen diagnostic prompt set**, disjoint from the
independent confirmation set. It first generates the ordinary target
continuation outside timed measurements, then passes future IDs (or deliberately
corrupted proposals) to the real V26 verifier. The future IDs are never
available to real methods. Every emitted sequence is compared against the
authoritative reference. A zero-delay, full-acceptance run measures a
configuration-specific optimistic ceiling, **not an absolute theoretical upper
bound**. The sensitivity grid reports measured controlled prefix outcomes and
adds specified per-proposal latencies to the observed elapsed time; those
additional delay projections are not measured real drafter results. One
optional physical-delay arm injects a real wall-clock delay.

Start on the tested 0.8B model before downloading larger targets:

```bash
git pull origin main
mkdir -p logs
RUN=logs/v26-scale-smoke-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_scale_all.py \
  --stage smoke --models 0.8b --gpus auto --dtype bfloat16 \
  --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
```

#### BF16 exactness correction and checkpoint-only retest

The first BF16 scaling smoke revealed a divergence at generation offset 12
in both the experimental optimized greedy control and V26. The original
cached greedy and HF greedy paths agreed. Native T=1 recurrent and last-logit
projection were both active on that run; the logs do not isolate which
optimization caused the mismatch. Both are now **disabled by default** for
the scaling track. Explicit `--native-greedy` and `--last-logits` remain
experimental options. The native preflight now uses six disjoint calibration
texts, 48 generated tokens, and the original full-logit control. Numerical
block verification is still audited separately; mismatches are rejected,
not hidden or treated as valid speedups.

To retest the failed smoke without collecting teacher tokens or retraining,
use the existing BF16 checkpoint. The retest schedules only the oracle,
accuracy, and comparative evaluation jobs on idle GPUs:

```bash
OLD=logs/v26-scale-smoke-20261227-162128
RUN=logs/v26-scale-retest-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_scale_all.py \
  --stage retest --models 0.8b --seeds 2601 --gpus auto --dtype bfloat16 \
  --reuse-checkpoint "$OLD/0.8b-seed2601-latent.pt" \
  --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v26_scale_results.py '$RUN'"
```

The two-prompt retest is a correctness smoke, not independent confirmation.
Do not overwrite the old results or stop other running GPU jobs. A prior
oracle run with the experimental execution flags is a separate diagnostic
and cannot admit a default-policy confirmation. The gate now checks every
recorded reference/control/candidate token sequence, prompt and repeat count,
and matching execution flags. Rerun the full oracle under the same policy
as confirmation. If block validation still fails, diagnose with
`--verify-backend original --checkpoint-mode off` (both launcher and runner
accept these switches); the same flags must be used for a matched oracle and
confirmation. This does not guarantee block exactness.

When smoke or retest passes, run the three matched target ceilings:

```bash
ORACLE=logs/v26-scale-oracle-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_scale_all.py \
  --stage oracle --models 0.8b 2b 4b --gpus auto --dtype bfloat16 \
  --oracle-limit 5 --oracle-tokens 128 --oracle-repeats 2 \
  --output-dir "$ORACLE" > "$ORACLE-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v26_scale_results.py '$ORACLE'"
```

The scheduler only uses idle allocated GPUs, respects GPU UUID locks, and
checks filesystem space plus recognizable user-quota output (12 GiB minimum
headroom by default; adjust after checking quota manually). The three ceiling
jobs can run concurrently. BF16 is chosen for the 24 GB A30 GPUs; never
compare its timing numerically to prior FP32 runs without a matched control.
Check model download/cache capacity as actual requirements can exceed the
headroom heuristic. The target model and checkpoint sizes and runtime peak
allocated bytes are reported; peak bytes include all resident models and
runtime state.

### Stage 2: Oracle-gated independent multi-seed confirmation

After reviewing the oracle report, run only the target models whose completed,
exact full-acceptance oracle attained the requested speed threshold (default
2×). A low oracle ceiling is a reason to stop, not train a new architecture.
This admission is a point-estimate screening decision, not a significance
claim. `--override-oracle-gate` explicitly allows negative-control studies.

```bash
RUN=logs/v26-scale-confirm-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_scale_all.py \
  --stage confirm --oracle-run "$ORACLE" --models 0.8b 2b 4b \
  --gpus auto --dtype bfloat16 --seeds 2601 2602 2603 \
  --teacher-tokens 262144 --train-steps 3000 --finetune-steps 1500 \
  --calibration-steps 500 --min-validation-examples 2000 \
  --confirmation-repeats 2 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 ".venv-qcenn/bin/python check_qwen_v26_scale_results.py '$RUN'"
```

By default the enlarged corpus is authored/synthetic prompt material with
teacher-generated continuations; it is **not** a downloaded human corpus.
To add authorized natural text, pass
`--natural-jsonl /path/to/documents.jsonl`. Each line is a string or an object
with `text`, `document_id` and optional `chat` and `genre`. Document groups
remain split-disjoint; literal held-out prompts are filtered, but semantic
overlap is not guaranteed absent. The generated JSONL and its SHA-256 are
retained in the manifest. Different seeds train separate checkpoints and
split assignments using the same raw corpus. For model immutability, pass
`--revision 0.8b=COMMIT_SHA` (repeat per target, use the actual 40-character
SHA) to both stages; an unset revision is explicitly reported as unpinned.

A complete confirmation on all three sizes schedules nine training and
eighteen dependent accuracy/comparison jobs. It is intentionally much more
expensive than screening. Teacher collection remains in memory until final
training checkpoint save; quota preflight reduces, but does not eliminate,
risk of interruption. The checker requires three distinct checkpoint hashes,
matching corpus/budgets, paired accuracy, 50 independent prompts in at least
ten topic clusters, at least two repeats per prompt, exact IDs, actual learned
draft acceptance, and a lower paired 95% interval above 1× for **each** seed.
The stronger 2× gate requires the lower bound ≥2× for each seed. Comparisons
with HF baselines use the same target/prompts/device within each job; HF
external acceptance counters are unavailable and not inferred.

The native target recurrent kernel is experimental and opt-in. It is selected only on
successful calibration with an actual hook hit and sufficient speed gain;
fallback is the original target. The last-logits optimization is likewise opt-in. HF assisted/MTP/lookup may not support hybrid
recurrent caches with the installed Transformers stack. The local
prompt-lookup algorithm remains a separate baseline. The oracle, delay
projections and unsupported methods are never eligible for a real speedup
claim. Every real method's output IDs are independently checked.

## V26 — Prefix-Survival Speculative Decoding

V25 improved held-out accepted-prefix length but the expensive causal drafter
and target verification limited its end-to-end benefit. V26 retains the
original model, exact greedy reference and V25 source code. It separates
predictor quality from runtime savings and adds matched ablation controls.

| Version | Implementation | Evidence gate |
|---|---|---|
| V26.0 | Per-phase wall-clock ledger: target prefill/greedy, routing, proposal, snapshot, verification, replay, checkpoint restoration and residual overhead | CUDA-event and block-width reports; optional synchronized diagnostic timings are ineligible for speed claims |
| V26.1 | Teacher-forced prefix probability objective and free-running at-risk loss; teacher hidden/logit supervision | Compare to retrained V25 causal control on the same corpus |
| V26.2 | Triton intermediate recurrent-state recording on a disposable hybrid cache; restore accepted state, crop KV/convolution history | All forced rejection positions, two calibration inputs, continuation and hidden-state checks; original transaction fallback |
| V26.3 | Folded input gates, fused GRU update and fixed-horizon CUDA graphs for the drafter | Identical proposed IDs and close confidence on calibration, at least 2% p90 gain vs eager; no target graph claim |
| V26.4 | Cheap context/anchor gate and rejection cooldown, before paying for the proposal | Hardware cost table; bypass ablation |
| V26.5 | Shared frozen shortlist rows of the actual teacher LM head, trainable student hidden mapping and OOV head | Matched independent vocabulary head; checkpoint pins the target revision |
| V26.6 | Confidence-adaptive horizon, calibrated verification costs and free-running prefix survival | Fixed-horizon ablation; log actual horizons and accepted lengths |
| V26.7 | Larger versioned synthetic natural-language teacher corpus and optional local document-grouped JSONL | Topic/document-disjoint splits, normalized deduplication, separate confirmation and corpus hashes |
| V26.8 | FastEval-50, generation/long/legacy, retrieval-free ablations and independent 50-prompt confirmation | Exact token IDs, zero regressions, matched checkpoint hash, paired topic-cluster interval over two repeats |

For a horizon of H, training rewards the expected accepted-prefix surrogate
`sum_j product_{i<=j} p_i(y_i)` along the teacher-forced trajectory. The
free-running task includes the first mismatch but masks the unreachable suffix,
rather than treating incorrect-prefix continuations as correct predictions.
At inference, the gate, measured p90 proposal cost, calibrated hazards and
profiled verifier modes determine whether to speculate and how far.

Prefix checkpointing adds temporary recurrent state storage, bounded by
`--checkpoint-budget-mb` (256 MiB by default). It only supports recognized
hybrid cache contracts with convolution past recording and append-only KV.
Unsupported or numerically failing widths are excluded; runtime contract
failures fall back to V24 transactional verification without committing the
failed trial. CUDA graph capture is batch-1 and drafter-only; CSR/COO capture is
disabled, while dense and native packed paths are tested. Fusion can allocate
extra precomputed tables, reported in each worker's proposal profile. None of
these experimental paths is assumed faster merely because it exists.

### Run V26 on the GPU cluster

Start with the smoke check, which evaluates two prompts per selected suite:

```bash
git pull origin main
mkdir -p logs
RUN=logs/v26-smoke-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_all.py \
  --gpus auto --mode smoke --dtype float32 --latent-only \
  --gpu-idle-grace 60 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
```

If all smoke jobs pass, start the larger screening run. It evaluates
FastEval-50, Generation-10, a retrieval-free Generation-10 and component
ablations; training and profiling can run concurrently.

```bash
RUN=logs/v26-screen-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_all.py \
  --gpus auto --mode full --stage screen --dtype float32 \
  --teacher-tokens 131072 --train-steps 2000 --finetune-steps 1000 \
  --calibration-steps 300 --min-validation-examples 2000 \
  --shortlist 8192 --block 8 --dim 192 --batch-size 32 \
  --latent-only --gpu-idle-grace 60 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
```

Optional: append `--corpus-file /path/to/documents.jsonl` to training. Each line
is a JSON string or object such as
`{"document_id":"doc-1","text":"A natural-language continuation prompt."}`.
Provide enough distinct documents for all three splits. The built-in data are
synthetic prompts followed by teacher-generated continuations; external
human-authored training data are not automatically downloaded.

```bash
tail -f "$RUN-launch.log"
watch -n 15 ".venv-qcenn/bin/python check_qwen_v26_results.py '$RUN'"
```

After reviewing screening, reuse that exact checkpoint for confirmation:

```bash
SCREEN="$RUN"
RUN=logs/v26-confirm-$(date +%Y%m%d-%H%M%S)
nohup .venv-qcenn/bin/python -u run_qwen_v26_all.py \
  --gpus auto --mode full --stage full --dtype float32 \
  --reuse-trained-checkpoint "$SCREEN/v26-latent.pt" \
  --latent-only --confirmation-repeats 2 --gpu-idle-grace 60 \
  --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
```

Read the JSON data and per-worker CUDA, checkpoint and proposal profiles as
well as the summary. `v26_adaptive` is the prespecified primary method;
`v26_greedy` is the matched optimized greedy control. A 2× claim requires a
matching FastEval-50 accuracy pass, complete independent confirmation with
exact IDs and actual speculative contribution, and a lower paired 95%
interval of at least 2× against optimized greedy. The report retains slow
methods and disabled paths. A separate `--sync-phases` run measures synchronized
phase costs (diagnostic only). No V26 GPU result or 2× speedup is claimed
before cluster execution.

## V25 — Causal Spectral Multi-Token Prediction

V25 tests the predictor and target execution path independently. V24 showed
that short speculative blocks were much more expensive than a cached greedy
step, while the direct parallel heads rarely produced useful accepted prefixes.
V25 therefore changes both the sequence model and the actual GPU kernels.
The original target weights, greedy reference, and V24 implementation are
unchanged.

| Version | Implementation | Validation |
|---|---|---|
| V25.0 | CUDA-event and wall-clock measurements for single versus block cached target execution; optional PyTorch Chrome kernel trace | Two calibration texts per context; multiple widths and continuation checks |
| V25.1 | Experimental Triton FP32-state gated-delta recurrent kernel for short cached blocks, plus Qwen recurrent callable alternative | Only dispatch if exact token checks and ≥5% wall gain at every sampled context/seed for a width; transactional profile must also pass; original path otherwise |
| V25.2 | GRU state conditioned on target hidden state, known anchor, and each preceding student prediction | Matched parallel control; scheduled sampling followed by free-running fine-tuning |
| V25.3 | Prefix-weighted hard labels, coarse teacher-logit KD, and aligned cosine hidden-state distillation | Causal logit-only vs hidden+logit ablation; future teacher states used exclusively as loss targets |
| V25.4 | Versioned synthetic teacher corpus with 120+ topics and 16 formats, topic-disjoint train/calibration/validation and 50 separate confirmation prompts | Default runner budget 65,536 tokens; train-only vocabulary and retriever |
| V25.5 | Native packed int8 coefficient/index/FP32 scale Triton spectral operator | No expanded CSR or dense reconstructed weights in packed layers; compares identical QAT weights with CSR; actual runtime numerical/proposal preflight |
| V25.6 | FastEval-50, generation/long/legacy, independent topic-cluster confirmation and retrieval-free ablations | Exact IDs, zero regressions, ≥2 repeats, lower paired 95% interval against optimized greedy; matched checkpoint SHA-256 |

A causal rollout uses the teacher's hidden state **before** the known anchor
to initialize the student. At future offset j the student observes the
previous token prediction, computes recurrent state and emits a distribution.
Only supervised training can substitute a preceding ground-truth token.
The future hidden-state regression target corresponds to the target state
predicting that same future token. Evaluation always uses free-running
predictions. The model learns only a drafter, not a new target LLM.

The recurrent operator implements the gated-delta update with cached state
held in FP32, processing Qwen's short cached blocks without the chunked
triangular solve. It does not modify Qwen's convolution or attention cache,
nor implement arbitrary recurrent-cache cropping. V24's transactional
snapshot/whole-chunk commit/partial-replay strategy still protects rejected
trials. Finite preflight is not a proof of exactness, so every generated
sequence is audited against original cached greedy. Unsupported CUDA,
Triton, model geometry, numerical mismatches, or non-profitable kernel
widths retain the original verifier. The Qwen native recurrent callable
may itself use a PyTorch fallback depending on the installed stack.

The packed spectral kernel performs input DCT, packed sparse spectral
reduction, and inverse output DCT without reconstructing the weight
matrix. Codes are stored in int8 but scaled and accumulated in FP32;
this is **not** an INT8 tensor-core or INT4 arithmetic performance claim.
Unavailable or mismatching packed implementations are omitted, not
reported as packed successes. Dense parallel, causal logit-only, causal
hidden+logit, causal CSR and packed causal are distinct controls.

### Staged CUDA experiments

Run the integration check first, then a larger screen. The idle-GPU launcher
honors the visible allocation and never terminates existing jobs. The
training job and standalone profiler can run concurrently; subsequent
evaluation workers share the trained checkpoint but profile their own GPU.

```bash
python -u run_qwen_v25_all.py --gpus auto --mode smoke --latent-only --trace-cuda

python -u run_qwen_v25_all.py --gpus auto --mode full --stage screen \
  --teacher-tokens 65536 --train-steps 2000 --finetune-steps 1000 \
  --calibration-steps 300 --min-validation-examples 2000 \
  --block 8 --dim 192 --batch-size 32 --latent-only --gpu-idle-grace 60

python check_qwen_v25_results.py logs/v25-SCREEN-RUN
```

The screen runs FastEval-50 and ten generation prompts; the optional
retrieval-free run isolates neural acceptance. After checking exactness,
held-out prefix length, proposal latency and target profiling, explicitly
start the larger independent confirmation without retraining:

```bash
python -u run_qwen_v25_all.py --gpus auto --mode full --stage full \
  --reuse-trained-checkpoint logs/v25-SCREEN-RUN/v25-latent.pt \
  --confirmation-repeats 2 --latent-only --gpu-idle-grace 60

python check_qwen_v25_results.py logs/v25-SCREEN-RUN logs/v25-CONFIRMATION-RUN
```

Use the same dtype/model and width restrictions as the training checkpoint.
The fixed independent primary is the dense causal hidden+logit method;
a packed or recurrent increment is separately measured, never inferred
from compression alone. A combined speedup can include retrieval. Neural
increment claims require a retrieval-free comparison and positive direct
acceptance; kernel increment requires actual dispatch calls. The result
checker requires a matching FastEval-50 checkpoint and independent
confirmation before reporting 2x. No observed V25 CUDA speedup has yet
been established.

Source: [causal predictor](qwen_v25_causal.py), [corpus](qwen_v25_corpus.py),
[training](qwen_v25_train.py), [kernels](qwen_v25_kernels.py),
[verifier](qwen_v25_verify.py), [runner](run_qwen_v25.py),
[launcher](run_qwen_v25_all.py), [tests](tests/test_qwen_v25.py).

## V24 — Verifier-aware direct spectral speculation

V23.4 reached 96.22% initial vocabulary spectral energy retention and 71.88%
context energy retention in the full 32,768-token teacher experiment, but its
CSR representation was larger than dense FP32 at runtime. In the latent-only
Generation-50 experiment it accepted only 18/150 draft tokens; all 50
speculative blocks required replay. Verification and replay consumed about
97% of speculative round time. The 3.13x legacy speedup was attributable to
retrieval, not the spectral drafter.

V24 changes the entire decode path, with separate measurable stages:

| Version | Implemented | Controls and limitations |
|---|---|---|
| V24.0 | Per-GPU cache/verification/replay profile by context length, block width, rejection position, strategy | Genuine sequential reference, injected wrong candidates, continuation check; report median and p90 |
| V24.1 | Full-block, anchor-first, chunk-2 and chunk-4 transactions | Commit complete verified chunks; replay only failed chunk's accepted prefix; boundary rejection requires no replay; no recurrent state crop |
| V24.2 | Direct one-pass future-token heads, hard-label and temperature-soft teacher distillation | Train/calibration/validation split by topic; top-k in-shortlist teacher mass plus residual class, not renormalized top-k; no target weight updates |
| V24.3 | Hardware-calibrated width/strategy selection and greedy fallback | Conservative measured costs, calibrated prefix survival, online retrieval updates and bounded optional diagnostic probes |
| V24.4 | V23.4 independent tile top-K DCT applied to direct model context and vocabulary projections | Common dense KD initialization, matched additional fine-tuning, sparse COO training / cached CSR/COO inference; no fused/native INT4 kernel |
| V24.5 | Cached greedy, optimized greedy, V19/V20, hard/direct KD/full-replay/sparse comparisons | Independent 50-prompt confirmation on ten disjoint topics, two repeats by default, prompt/topic-cluster bootstrap and exact token audit |

For a candidate of length k (excluding the target-known anchor), let S(j)
be the predicted probability that its first j tokens agree with the target.
The expected committed count is 1 + sum(S(j)); P(A=j)=S(j)-S(j+1), with
S(0)=1 and S(k+1)=0. The controller sums the measured p90 costs of each
possible acceptance outcome, adds proposal cost and selects a profitable
width and cache strategy, or takes a greedy step. The per-worker proposal
latency is measured on a stored calibration input. Unmeasured rejection
positions use the slower neighboring profile measurement, and context
lengths above the profile use the worst measured context. These are
heuristics, not guaranteed runtime bounds. The controller may abstain on
all candidates when no profitable verifier configuration exists.

Full-block and chunked transactions use the existing selective cache
snapshot preflight (falling back to full copies). For Qwen hybrid state,
partial commits are exact *whole-chunk* commits rather than KV-only crop:
each boundary token is validated using the preceding chunk's last logit.
A rejected partial chunk is discarded and its accepted prefix replayed from
the last committed state. This technique can reduce replay length or avoid
replay entirely at a boundary, but extra forward calls may outweigh savings.
The profile disables any width/strategy where the committed prefix or
subsequent two sequential tokens differ from the reference; every timed
evaluation still audits the complete output. It does not prove equivalence
on unseen prompts, and an exactness failure makes the result ineligible.

The original cached greedy implementation is reported for historical
comparison. V24 also measures an optimized greedy control with the same
target wrapper; optional last-logit truncation is used only when the model
signature exposes it and a disposable continuation check passes. The
headline V24 confirmation requires exactness, no regressions, positive
accepted tokens, no forced probes, two repeats on all 50 held-out prompts,
and a lower paired bootstrap interval above 1x against optimized greedy
(2x for a 2x confirmation). This establishes an overall hybrid speedup only,
not necessarily a sparse-drafter contribution. A spectral increment claim
additionally requires a retrieval-free comparison against V24 dense with
positive direct acceptance and no forced probes. Bootstrap intervals
cluster repeated prompts by topic on independent confirmation; they are
descriptive and not broad population guarantees.

### CUDA quick start

```bash
# Integration check, separate run directory.
python -u run_qwen_v24_all.py --gpus auto --mode smoke \
  --suites fast generation confirmation --latent-only --gpu-idle-grace 60

# Full matched experiment. Profile each worker GPU independently.
python -u run_qwen_v24_all.py --gpus auto --mode full \
  --teacher-tokens 32768 --train-steps 1000 --finetune-steps 1000 \
  --calibration-steps 300 --min-validation-examples 2000 \
  --block 8 --dim 192 --batch-size 32 --teacher-topk 32 \
  --temperature 2 --kd-weight 0.5 --spectral-block 8 --spectral-rank 4 \
  --suites fast generation long legacy confirmation --confirmation-repeats 2 \
  --latent-only --gpu-idle-grace 60
```

Profile alone (no teacher collection or training):

```bash
python -u run_qwen_v24.py --gpu 6 --profile-only \
  --profile-widths 2 3 4 5 6 7 8 9 16 32 64 128 \
  --profile-contexts 64 512 2048 --profile-repeats 2 \
  --output logs/v24-profile-gpu6.json
```

The train job profiles first, then creates `v24-latent.pt`, a metrics JSON
and a profile JSON. The shared launcher schedules six dependent evaluation
jobs on idle allocated GPUs (when `--latent-only` is set), writes
`status.json`, individual progress logs and incremental JSONs. Each worker
measures its own verifier and proposal costs before timing tests. The
latent-only job includes one optional explicitly labeled neural diagnostic
probe per question (set `--diagnostic-probes 0` for a no-forced-probe
ablation); it is not eligible as independent confirmation. V19 and V20
comparison controls use the same V24 train-only n-gram corpus; they are
not identical to historical V19/V20 checkpoint results. Existing V23
checkpoints are incompatible with V24. A successful V24 checkpoint can be
reused with `--reuse-trained-checkpoint PATH`.

See [verification](qwen_v24_verify.py), [direct model](qwen_v24_direct.py),
[training](qwen_v24_train.py), [controller](qwen_v24_decode.py),
[runner](run_qwen_v24.py), [launcher](run_qwen_v24_all.py) and
[tests](tests/test_qwen_v24.py). CUDA performance remains to be measured;
the pure simulated hybrid-cache tests establish transaction semantics only.

## V23.4 — Block-adaptive sparse spectral computation

V23.4 replaces the shared rectangular frequency support with **individual top-K
DCT coefficients in each weight tile**. The previous adaptive experiment
reported 66.84% initial vocabulary energy retention for V23.2 (shared
weight-PCA), versus a 96.22% unrestricted DCT top-K oracle at the same
coefficient budget. V23.4 implements that oracle's selection algorithm, but
the historical energy result is not a new measured speedup or quality result.

For each padded spatial weight tile W[a,b], compute the orthogonal DCT
F[a,b] = C W[a,b] C^T, choose the K largest absolute entries (independently
for each tile), and store their local positions, signed quantized values and
one scale. Quantization-aware fine-tuning updates the retained coefficients
with a straight-through estimator while holding the selected support fixed.
At inference transform input blocks with C, multiply by the concatenated
sparse frequency matrix, then apply C^T to output blocks. The forward
path does not reconstruct the original dense matrix.

| Variant | Support | Computation |
|---|---|---|
| V23.0 | Fixed rectangle | Reduced dense GEMM |
| V23.1 | Shared adaptive rectangle | Reduced dense GEMM |
| V23.2 | Shared orthogonal PCA basis | Reduced dense GEMM |
| V23.3 | Activation-aware shared support | Reduced dense GEMM |
| V23.4 | Independent per-tile top-K | Sparse COO (training), cached CSR/COO (inference) |
| V21 matched control | Dense | Dense GEMM |

Default 8x8 tiles retain K=16 context coefficients and K=32 vocabulary
coefficients (same counts as previous structured methods). For a complete
tile this costs 36 or 68 encoded bytes respectively, including one-byte
positions, one-byte codes and an FP32 scale, versus 256 dense FP32 bytes.
This is a matched **coefficient** budget, not identical storage: CSR index
arrays, expanded floating-point values, and the basis also contribute to
runtime size. Unstructured sparsity and DCT transforms can be slower than
reduced dense GEMM on GPUs. All variants retain the same exact target
verifier and publish matched held-out prefix, proposal latency, end-to-end
generation and memory metrics. V23.4's CUDA implementation uses PyTorch
sparse matrix multiplication, not a custom fused or native integer kernel.
Auto mode attempts CSR and falls back explicitly to COO if CSR operations
are unsupported; `--sparse-backend csr` or `coo` forces a backend.

### Run V23.4

```bash
# First validate sparse forward/backward and the GPU checkpoint path.
python -m unittest discover -s tests -p test_qwen_v234.py -v
python -u run_qwen_v234_all.py --gpus auto --mode smoke --gpu-idle-grace 60

# Matched full experiment: train once, then evaluate on idle allocated GPUs.
python -u run_qwen_v234_all.py --gpus auto --mode full \
  --teacher-tokens 32768 --train-steps 1000 --finetune-steps 1000 \
  --calibration-steps 300 --min-validation-examples 2000 \
  --block 4 --batch-size 32 --spectral-block 8 --spectral-rank 4 \
  --suites fast generation long legacy --latent-only \
  --sparse-backend auto --gpu-idle-grace 60
```

The launcher writes `logs/v23_4-<timestamp>/status.json`, individual
progress logs, `v23_4-latent.pt`, and `v23_4-latent.metrics.json` (including
initial retained energy, index bytes, runtime nnz, backend and proposal
latency). Evaluation JSON includes exactness/accuracy, acceptance and
speedup against greedy, dense control and V23.2. A V23.4 checkpoint is not
interchangeable with a V23.1–V23.3 checkpoint. A successful V23.4 checkpoint
may be reused with `--reuse-trained-checkpoint PATH` and matching model
settings. The full launcher uses at most five GPUs concurrently during
evaluation (one per suite/ablation) after the shared single-GPU training
phase; busy or unallocated GPUs are never commandeered.

See [sparse model](qwen_v234_sparse.py), [runner](run_qwen_v234.py),
[launcher](run_qwen_v234_all.py), and [tests](tests/test_qwen_v234.py).

## V23.1–V23.3 — adaptive spectral codec experiments

The initial V23 smoke test reported 9.91x encoded and 2.26x runtime weight compression in the selected projections, but 0.875x proposal speed (slower than dense). Both dense and QAT had 6.25% individual token agreement; this is equality of a weak aggregate score, **not** evidence of identical predictions. Initial retained energy was approximately 24.9% in the context projection and 50.05% in the vocabulary projection, close to the retained coefficient ratios. These preliminary measurements use only 146 validation windows.

The follow-on experiment controls the coefficient budget, shared dense initialization, optimization budget and teacher split while changing the basis or support:

| Variant | Method | Operation |
|---|---|---|
| V21 matched control | Dense | Original projections, same prefix-weighted objective |
| V23.0 | Fixed DCT | Low-frequency rectangle |
| V23.1 | Structured adaptive DCT | Alternating top-K shared row/column supports selected by training-weight DCT energy |
| V23.2 | Learned orthogonal basis | Shared tile input/output eigenvectors of weight Gram matrices (weight-PCA; basis fixed during QAT) |
| V23.3 | Activation-aware DCT | Select shared support from DCT weight energy times per-input-block activation second moments, collected on TRAIN split only |

V23.1's structured support is not arbitrary per-tile top-K. For each non-fixed variant we also report unrestricted per-tile DCT top-K retained energy as an oracle diagnostic at the same coefficient budget. V23.2's basis is data-derived and orthogonal, but is not gradient-learned jointly during QAT; it uses uniform coefficient quantization rather than a frequency penalty. V23.3's activation-energy score is a diagonal approximation that ignores cross-frequency and cross-block correlations. All practical variants use regular reduced floating-point matrix multiplication, serialized adaptive bases where needed, and the original exact Qwen verifier. Basis tensor storage is included in encoded memory accounting. V23.4 below implements the previously diagnostic per-tile top-K support. Fused Triton and native INT4/INT8 computation remain future work.

The new objective weights token position j by decay^j (default 0.7), because a rejection prevents later token acceptance. All methods, including the dense control, receive the identical objective. This changes the training setup relative to historical V21/V23 results; compare within this experiment.

### Focused GPU 6 run

```bash
# Integration check, separate output directory
python -u run_qwen_v23_adaptive_all.py --gpus 6 --mode smoke

# Larger teacher split, at least 2,000 held-out windows, 4-token blocks.
# Both the initial and additional matched training phases use 1,000 steps.
python -u run_qwen_v23_adaptive_all.py --gpus 6 --mode full \
  --teacher-tokens 32768 --train-steps 1000 --finetune-steps 1000 \
  --calibration-steps 300 --min-validation-examples 2000 \
  --block 4 --batch-size 32 --spectral-block 8 --spectral-rank 4 \
  --suites fast generation
```

The launcher checks GPU allocation and idle processes, trains once, then evaluates the matched methods. A 30-second bounded idle grace period (configurable via `--gpu-idle-grace`) prevents transient driver cleanup after training from aborting the next job. If training has already succeeded, `--reuse-trained-checkpoint PATH` skips training and evaluates the existing compatible checkpoint in a fresh run directory. Neither option overrides the allocated GPU visibility or interrupts another process. Optional `--suites long legacy` and `--latent-only` extend the run. The same runner exposes bit width, rank, tile size, prefix decay, latent trajectories and training budgets for separate rate/distortion experiments. Low-bit codes currently occupy one byte each; 4-bit quantization is not packed/native INT4 execution. Training writes a small `v23_3-latent.metrics.json` report beside the checkpoint, including retained energy, storage, proposal latency and held-out prefix agreement. This is a staged experiment rather than a full factorial sweep.

See [adaptive bases](qwen_v23_adaptive.py), [runner](run_qwen_v23_adaptive.py), [launcher](run_qwen_v23_adaptive_all.py) and [tests](tests/test_qwen_v23_adaptive.py).

## Qwen V23 — JPEG-inspired spectral weight compression

V23 investigates whether trained drafter weights can be treated as blocks of a 2D numeric array, compressed with a low-frequency **discrete cosine transform (DCT)** and quantization, and multiplied in reduced frequency coordinates. This is inspired by JPEG, but is not a JPEG codec. Weight rows and columns are not pixels; whether low frequencies preserve useful learned structure is an experimental question.

For each weight tile W, the retained spectral coefficients are F = C_out W C_in^T, where C matrices contain the first retained rows of an orthonormal DCT-II basis. With tile-local frequency-weighted symmetric quantization, inference computes:

```text
z = C_in x
r = F_quantized z       # reduced block matrix multiplication
y = C_out^T r + bias    # inverse output transform, crop padded entries
```

The actual implementation batches the block transforms, multiplies one smaller packed frequency matrix, and never reconstructs the full spatial weight matrix during inference. It stores signed 8-bit coefficient codes (including when fewer quantization bits are selected) and float per-block scales in the checkpoint. A reduced **floating-point** matmul cache is built once on loading. This is not a native integer GEMM; its cache and transform bases occupy memory, and transform/kernel overhead may eliminate a latency gain.

Only the V21 drafter's context projection and vocabulary output projection are compressed. In particular, the vocabulary head retains all output frequencies by default because adjacent token IDs need not have smooth relationships. The Qwen target remains completely uncompressed and is still responsible for verification and replay.

| Variant | Treatment | Training |
|---|---|---|
| V21 dense control | Dense projections | Common dense initialization + matched fine-tuning |
| V23-PTQ | DCT truncation + quantization | Compress final dense control, recalibrate acceptance |
| V23-QAT | Trainable retained frequency coefficients + straight-through quantization | Common initialization + matched spectral fine-tuning |

The default is an 8x8 tile, four retained input frequencies, four retained context-output frequencies, full vocabulary-output rank, and 8-bit codes. Diagnostics include retained spectral energy and padded Frobenius reconstruction error at projection time, encoded and cached matrix sizes, total checkpoint tensor bytes, proposal latency, and held-out prefix agreement. All controls use the same teacher split, shortlist, target dtype and acceptance verification. No GPU speedup or novelty claim has been established for V23.

### Run V23 on GPU 6 or other idle allocated GPUs

```bash
python -m unittest discover -s tests -p 'test_qwen_v*.py' -v

# Smoke test (two cases per suite and smaller training budget)
python -u run_qwen_v23_all.py --gpus 6 --mode smoke --latent-only

# Full matched runs (train once, evaluate FastEval, GenerationEval, Legacy,
# LongEval and an optional retrieval-disabled ablation)
python -u run_qwen_v23_all.py --gpus 6 --mode full --latent-only
```

The launcher checks the allocated physical GPU is idle, does not kill existing jobs, trains the variants once, and reuses the checkpoint. Use `--gpus auto` for all visible idle allocated GPUs. Checkpoint schema is distinct from V21 and V22.

For a focused training and evaluation experiment:

```bash
python -u run_qwen_v23.py --gpu 6 --dtype float32 --train-only \
  --teacher-tokens 16384 --train-steps 400 --finetune-steps 400 \
  --spectral-block 8 --spectral-rank 4 --spectral-bits 8 \
  --checkpoint logs/v23-spectral.pt

python -u run_qwen_v23.py --gpu 6 --dtype float32 --suite generation \
  --limit 50 --tokens 256 --reuse-checkpoint --compare-v19 \
  --checkpoint logs/v23-spectral.pt --output logs/v23-generation50.json
```

Adjust `--spectral-rank`, `--spectral-bits`, `--head-output-rank`, and `--frequency-penalty` for rate/distortion ablations, matching settings when loading. All three drafter models are always evaluated alongside greedy and (by default) V20. The reduced matrix is not a replacement for target computation. See [spectral implementation](qwen_v23_spectral.py), [runner](run_qwen_v23.py), [launcher](run_qwen_v23_all.py) and [tests](tests/test_qwen_v23.py).

## Qwen V22 — cellular neural network block denoising

V22 tests a classical **cellular neural network (CeNN)** as a lightweight substitute for V21's Transformer denoiser. This is a new experimental implementation, not a claim that CeNN itself is novel or that an existing quantum CeNN is reproduced. Qwen's weights, target verifier, conditional prior and posterior, training corpus, token shortlist, prefix hazard calibration, and runtime budget policy are unchanged.

Each of the future-token positions is a cell with a vector state. Shared radius-one grouped feedback and control templates update every cell in parallel at each internal time step:

```text
y(t) = clip(x(t), -1, 1)
x(t+1) = (1-dt) x(t) + dt [A*y(t) + B*u + bias]
```

Here `u` is the input built from the committed target hidden state, known next token, masked-position embedding and optionally Gaussian latent variable. The feedback template has per-output-channel absolute row sum at most `rho`; for fixed input, the ideal real-valued state update is contractive in the infinity norm with bound `1-dt+dt*rho` (0.92 at the default dt=0.8, rho=0.9). This bound does not apply to the entire denoiser, token probabilities, acceptance, or runtime. Three recurrent updates by default use the same local templates, zero boundary padding and eight channel groups.

| Matched method | Denoiser | Latent |
|---|---|---|
| V21 control | Transformer | Conditional Gaussian |
| V22 | CeNN | Conditional Gaussian |
| V22 deterministic | CeNN | Zero, independently trained |
| V20 / V19 | Retrieval | None |
| Cached greedy | Target only | None |

All neural variants are trained on the same disjoint teacher splits with the same loss, optimization budget and shortlist. The CeNN and Transformer architectures are not parameter-matched; reports include both total and denoiser parameter counts, held-out agreement, prefix survival Brier score, proposal latency (including tensor-to-host conversion but excluding target calls), and end-to-end generation speed. The retrieval-disabled GenerationEval run isolates trained proposals from local or n-gram retrieval. No GPU performance or novelty claim has been established for V22.

### Run V22 on idle allocated GPUs

```bash
python -m unittest discover -s tests -p 'test_qwen_v*.py' -v

# Smoke test: two cases per suite and smaller training budget
python -u run_qwen_v22_all.py --gpus auto --mode smoke --latent-only

# Full matched evaluation: greedy, V19, V20, V21, V22, deterministic CeNN
python -u run_qwen_v22_all.py --gpus auto --mode full --latent-only
```

The launcher trains the three neural models once, then schedules the FastEval-50, GenerationEval-50, LongEval-50, fixed-length legacy (six cases, 2,048 tokens) and optional retrieval-disabled GenerationEval-50 experiments across idle allocated devices. It reuses the V20/V21 launcher's UUID isolation, process checks and lock files; busy GPUs are skipped and existing jobs are not terminated. The per-run directory includes logs and atomic status.json. V22 checkpoint schema is separate from V21. Use a unique directory for each run.

To explore the number of cellular updates or feedback strength directly, train and evaluate using the same settings, for example:

```bash
python -u run_qwen_v22.py --gpu 6 --dtype float32 --train-only \
  --cenn-steps 3 --cenn-rho 0.9 --train-deterministic \
  --train-transformer-control --checkpoint logs/v22-cenn3.pt

python -u run_qwen_v22.py --gpu 6 --dtype float32 --suite generation \
  --limit 50 --tokens 256 --cenn-steps 3 --cenn-rho 0.9 \
  --reuse-checkpoint --checkpoint logs/v22-cenn3.pt \
  --compare-deterministic --compare-transformer-control --compare-v19 \
  --output logs/v22-cenn3-generation50.json
```

See [V22 runner](run_qwen_v22.py), [CeNN module](qwen_v22_cenn.py), [GPU launcher](run_qwen_v22_all.py) and [tests](tests/test_qwen_v22.py).

## Qwen V21 — variational latent block denoising

V21 is a target-specific experimental variational **absorbing-mask block denoiser**, not the official DFlash diffusion checkpoint. It aims to extend V20 beyond retrieval without changing Qwen target weights, and to evaluate whether continuous latent inference pays for its own cost.

- **Conditional prior and posterior:** the prior conditions on the target's last committed hidden state plus its known next token. A training-only posterior sees the future teacher block. The objective combines masked-token denoising, an all-mask prior reconstruction term and a Gaussian KL regularizer. The first inference trajectory uses the prior mean, additional trajectories sample the prior in one batched pass; one or two parallel denoising passes are supported.
- **Prefix survival estimator:** independently fitted conditional hazards estimate the probability of accepting each successive token. The first rejection censors later conditional observations; held-out Brier score and actual prefix acceptance are reported. This is not a guaranteed confidence bound.
- **Risk-aware action:** predicted prefix mean and variance inform the estimated committed-tokens-per-cost score. The V20 budget, cooldown and exact target verifier still control actual transactions, including charging proposal-only misses. Retrieval remains available on predictable sequences.
- **Independent data:** teacher prompts are split by topic into train, calibration and validation groups. Greedy teacher futures are used only during preparation. The shortlist is derived from training tokens only; out-of-vocabulary predictions terminate draft prefixes. The deterministic ablation is independently trained with the same denoiser architecture and a constant zero latent variable.
- **Evaluation:** matched greedy, V20, V21, and optionally the deterministic ablation on the same target, prompts and lengths. Report separate latent/retrieval acceptance, predictive Brier score, query-only costs, raw token sequences and exactness. Report training cost separately. A measured speedup of V21 cannot be attributed to the latent component without comparison and ablation.

There are **no GPU results yet for V21**. The design is experimental: a small teacher corpus and shortlist may constrain coverage; the model may fail to generate sufficient accepted novel continuations. Target numerical agreement in block forwards is empirically audited, not universally guaranteed.

### Run V20 and V21 on all idle allocated GPUs

The launcher is deliberately restricted to idle, visible devices. It does not kill existing jobs, trains the latent and deterministic drafters once, and reuses the checkpoint across all V21 suites.

```bash
python -m unittest discover -s tests -p 'test_qwen_v*.py' -v

# Quick integration check (two cases per suite and smaller training budget)
python -u run_qwen_v20_v21_all.py --gpus auto --mode smoke

# Full experiments plus retrieval-disabled generation ablation
python -u run_qwen_v20_v21_all.py --gpus auto --mode full --latent-only
```

The full run schedules fast (50), generation (50), long (50) and fixed-length legacy (6) for V20 and V21, and optionally latent-only generation (50). One GPU begins V21 training while other idle GPUs process V20. If V21 training fails, dependent V21 evaluations are marked skipped; the V20 jobs continue. A nonzero exit indicates failed, blocked or skipped work. `--gpus 6 7` selects physical nvidia-smi indices in the existing allocation; each child is UUID-isolated and therefore logs cuda:0. Use only GPUs assigned to you. `--denoise-steps 2` trains calibration and evaluates the two-pass variant; `--dry-run` prints commands without launching processes. Each run has an independent logs directory and atomic status.json.

For individual experiments, train once and reuse the checkpoint:

```bash
python -u run_qwen_v21.py --gpu 6 --dtype float32 --train-only \
  --train-deterministic --teacher-tokens 16384 --train-steps 400 \
  --checkpoint logs/v21-latent.pt

python -u run_qwen_v21.py --gpu 7 --dtype float32 --suite generation \
  --limit 50 --tokens 256 --reuse-checkpoint --checkpoint logs/v21-latent.pt \
  --compare-deterministic --output logs/v21-generation50.json
```

For the latent mean-only ablation add `--latent-samples 1`; for retrieval-disabled V21 add `--source latent`. Each checkpoint is tied to the target model, precision and number of denoising steps. The CUDA or PyTorch model smoke test must be run in the actual installed environment.

See [V21 runner](run_qwen_v21.py), [latent module](qwen_v21_latent.py), [GPU launcher](run_qwen_v20_v21_all.py) and [tests](tests/test_qwen_v21.py).

## Qwen V20 — reliability and budget-gated speculation

V20 preserves the V19 transactional decoder as a separately timed reference. It targets the remaining overhead of speculative decoding on diverse output rather than optimizing repetitive continuations alone.

| Measured V19 reference (Qwen3.5-0.8B, A30, FP32) | V18 adaptive | V19 |
|---|---:|---:|
| Fixed-length legacy, 6 × 2,048 tokens | 4.709× | 8.631× |
| GenerationEval-50, 256-token cap, EOS-aware | 0.891× | 0.913× |
| FastEval-50, EOS-aware | 0.984× | 0.984× |

These are separate matched runs against cached greedy. V19's fixed-length benchmark contains highly repetitive text and is not a general-purpose speedup claim. All cases in the three reports matched the baseline token sequences; FastEval-50 scored 52% for both V19 and greedy. Subsequent paired V20 GPU measurements (same benchmark runs, FP32 A30) were 0.998× FastEval, 0.982× GenerationEval, and 3.439× fixed-length legacy, compared with V19's 0.985×, 0.912× and 8.916× respectively. All reported sequences matched greedy; FastEval accuracy remained 52%. The V20 LongEval result was not included in the retrieved archive. V20 reduces overhead in diverse generation but is substantially slower than V19 on the repetitive legacy suite. These point estimates use one timed repeat per case and exclude preparation costs.

### V20 changes

- **Evidence gate:** indexed suffix retrieval checks match length and agreement across observed continuations before initiating a transaction; weak and strong local matches have separate online state.
- **Confidence-limited exploration:** a sliding window of profitable/unprofitable *rounds* supplies a one-sided Wilson score per source/evidence regime. Uncertified regimes can explore within a small block-width cap; successful regimes can grow to 128 total tokens. This is a conservative heuristic, not a calibrated probability or proof of future profitability.
- **Estimated overhead ledger:** every request starts with four greedy-token cost units, replenishes 0.015 units per greedy step, credits realized estimated savings and debits losses. A predicted reserve must be affordable before verification; a cheaper probe can be selected. Unexpected cost overruns and debt are explicitly reported. This bounds reserved expenditure, not arbitrary future wall-clock cost.
- **Selective snapshot:** in auto mode, only initialized append-only attention KV tensors from the exact recognized dynamic cache class are eligible for sharing. Every recurrent, convolution and other state remains deep-copied. An installed-code structural check and disposable GPU preflight test isolation, logits and layer-state equivalence; unsupported layouts or failed checks use full snapshots. All actual evaluation sequences still require independent greedy agreement.
- **Diagnostics and reproducibility:** atomic per-case JSON, live ETA, first mismatch, strict FastEval-50 accuracy, source/evidence metrics, ledger reconciliation and reserve overruns, estimated avoided KV-copy bytes, verification and replay timings. A snapshot-time reading in ordinary mode is host-side enqueue time; use diagnostic `--profile-phases` to synchronize after copies (this adds overhead and does not qualify as a speedup claim).

### Run V20

```bash
python -m unittest discover -s tests -p 'test_qwen_v*.py' -v

# Matched greedy / V19 / V20 (same model, prompts, lengths and teacher data)
python -u run_qwen_v20.py --gpu 2 --dtype float32 --suite legacy \
  --tokens 2048 --train-tokens 1024 --width 128 --output logs/v20-legacy.json

python -u run_qwen_v20.py --gpu 3 --dtype float32 --suite generation \
  --limit 50 --tokens 256 --train-tokens 1024 --width 128 --output logs/v20-generation50.json

# EOS-aware quality audit
python -u run_qwen_v20.py --gpu 3 --dtype float32 --suite fast \
  --limit 50 --tokens 64 --train-tokens 1024 --width 128 --output logs/v20-fast50.json
```

Ablations: `--compare-full-snapshot` adds a matched V20 full-copy path; `--snapshot-mode full` forces safe full-copy mode; `--no-budget-gate`, `--no-confidence-gate`, and `--no-evidence-gate` disable individual decision gates. `--source local` / `--source ngram` isolate the V20 drafter (V19 retains its published default). `--compare-legacy` / `--compare-adaptive` include V18 references, and `--skip-v19` reduces run time. Use `--suite long --limit 50 --tokens 512` for realistic long generation and `--suite legacy-eos` to contrast natural stopping with fixed lengths. BF16 is a separate precision audit; no general numerical-exactness guarantee is implied by FP32 results.

See [V20 implementation](run_qwen_v20.py) and [CPU tests](tests/test_qwen_v20.py).

## Qwen V19 — reliability-gated speculation

V19 targets V18's overhead on unpredictable, EOS-aware generation without changing target weights. It uses measured single-token latency and the actual cost of draft, snapshot, verification and replay:

- **Probe → grow → cooldown:** begin with small draft blocks, grow geometrically after profitable full acceptance, shrink after partial acceptance, and use exponentially increasing per-source cooldowns after unprofitable attempts.
- **Indexed local long spans:** search observed history for the nearest suffix match with enough continuation; query the global n-gram only if no usable local draft is available. During cooldown, fall back to greedy decoding.
- **Transactional hybrid cache:** snapshot the complete cache, commit verified full blocks, and replay only the accepted prefix on rejection. No speculative state is reused after rejection.
- **Matched evaluation:** each output is compared with cached greedy token IDs. Reports include actual throughput, acceptance, target calls, replay counts, cooldowns, first mismatch, strict short-answer accuracy, and per-source timing. Results are saved after every case, with progress and ETA in logs.

The default gate is a heuristic (8-token initial block, 2-token minimum draft, 1.05× required local benefit, 8–128-token cooldown); these values are starting points, not validated optima. The controller resets for every sample. Numerical equivalence of block forwards to tokenwise forwards must be checked empirically, especially in BF16.

| Suite | Purpose | EOS |
|---|---|---|
| `legacy` | Historical six-prompt, fixed-length V15/V18 comparison | Ignored |
| `legacy-eos` | Same six prompts with natural stopping | Honored |
| `fast` | FastEval-50 strict short-answer accuracy | Honored |
| `generation` / `long` | 50 independent generation prompts per suite | Honored |

Run CPU-only tests (no model or CUDA required):

```bash
python -m unittest discover -s tests -p test_qwen_v19.py -v
```

Compare V19, V18 adaptive, legacy, and greedy using the same model and workload:

```bash
python -u run_qwen_v19.py --gpu 2 --dtype float32 --suite legacy \
  --tokens 2048 --train-tokens 1024 --width 128 --compare-adaptive \
  --output logs/v19-legacy.json

python -u run_qwen_v19.py --gpu 3 --dtype float32 --suite fast \
  --limit 50 --tokens 64 --train-tokens 1024 --width 128 --compare-adaptive \
  --output logs/v19-fast50.json
```

Use `--skip-legacy` for a faster greedy/V19 comparison, `--source local` or `--source ngram` for ablations, and `--dtype bfloat16` for a separate precision audit. Exit status 2 indicates a mismatch or accuracy regression. The report's `eligible_for_speedup_claim` requires all requested cases to finish, exact sequences, zero accuracy regressions, nonzero accepted draft tokens and measured speedup above 1×. It does not imply generalization beyond that suite. A real GPU speedup has **not yet been verified for V19**.

See [V19 implementation](run_qwen_v19.py) and [CPU control/cache tests](tests/test_qwen_v19.py).

## Qwen V15 — experimental GPU track

<table>
<tr><th>256 tokens</th><th>512 tokens</th><th>Observed agreement</th></tr>
<tr><td><strong>2.207×</strong><br>117.77 tokens/s</td><td><strong>2.846×</strong><br>147.78 tokens/s</td><td><strong>100%</strong><br>Across tested widths</td></tr>
</table>

Preliminary measurements on NVIDIA A30 GPUs, FP32, six evaluation prompts, 1024 teacher tokens per training prompt. Speedup is relative to the matched cached greedy baseline; throughput is the median across prompt/repeat runs.

| Block width | 256 tokens (5 repeats) | 512 tokens (3 repeats) |
|---:|---:|---:|
| 1 (baseline) | 53.37 t/s | 51.93 t/s |
| 8 | 1.421× | 1.582× |
| 12 | 1.766× | — |
| 16 | 2.028× | 2.440× |
| 24 | 2.145× | 2.668× |
| **32** | **2.207×** | **2.846×** |

```mermaid
flowchart LR
    A[Token history] --> B[Confidence-gated n-grams]
    A --> C[Local repeated spans]
    B --> D[Draft block]
    C --> D
    D --> E[Snapshot hybrid cache]
    E --> F[Target verification]
    F --> G{Full acceptance?}
    G -->|Yes| H[Commit trial state]
    G -->|No| I[Replay accepted prefix]
    I --> H
    H --> A
```

Reproduce the 512-token experiment in a Python environment with CUDA-enabled PyTorch and compatible Transformers:

```bash
python -u run_qwen_v15.py --gpu 0 --dtype float32 \
  --tokens 512 --train-tokens 1024 --widths 8 16 24 32 \
  --repeats 3 --output qwen-v15-long-fp32.json
```

The runner reports progress, estimated remaining time, per-run throughput and exactness. See [the V15 implementation](run_qwen_v15.py).

> [!NOTE]
> These are preliminary fixed-length results, not a general speedup guarantee. Generation does not stop at EOS, and repeated-span drafting can benefit from repetitive outputs. Independent EOS-aware evaluation, stronger baselines and lower-precision correctness remain open work. The original measurements were supplied as benchmark logs; raw reports are not linked here.

## Canonical LFM2.5 track

## Canonical CPU result page

**https://vtavakkoli.github.io/DFlash-Mini-Lab/**

The GitHub Pages site is generated from the unified LFM2.5 CPU workflow and reports speedup, tokens/second, acceptance, target-forward count, tokens/target-call, selector/correction work, exactness, and an animated mechanism explorer. The machine-readable source of truth is `benchmark.json`.

## Zero-install local runners

A fresh clone does **not** need `pip install .` or `pip install -e .`.

CPU:

```bash
python run_cpu.py
```

GPU:

```bash
python run_gpu.py
```

The runners add `src/` to `sys.path` themselves, download prepared artifacts from the persistent GitHub Release `lfm25-all14-artifacts-v1`, and verify every artifact by SHA-256 and byte size before use.

Downloaded artifacts:

```text
lfm_aux.pt
lfm_dspark.pt
v12_parareal.json
v14_simple_parareal.json
artifact-manifest.json
```

The target model weights are not redistributed; `LiquidAI/LFM2.5-350M-Base` is still loaded from Hugging Face.

Useful commands:

```bash
python run_cpu.py --smoke
python run_cpu.py --download-only
python run_gpu.py --smoke
python run_gpu.py --download-only
python run_gpu.py --check-only
python run_gpu.py --refresh-artifacts
python run_gpu.py --gpus all --dtype float32 --tune --cpu-threads 1
```

Use [parallel GPU benchmarks](../../docs/gpu.md#parallel-benchmarks) to distribute
prompt/repeat pairs across visible GPUs. Each pair keeps all 15 methods together.
If FP16 or BF16 fails exactness, the GPU runner retries the whole comparison once
in strict FP32 and records both attempts. Use `--no-fp32-retry` to disable this.

To tune each speculative method's verification length on your hardware:

```bash
python run_cpu.py --tune
python run_gpu.py --tune
```

All 14 methods now share suffix-only target output projection, target-device
greedy argmax, and an extra verified token after full draft acceptance. Normal
decoding also uses the optimized target output path. `--tune` measures widths
1, 2 and 4 on separate calibration prompts and records per-method selections in
`benchmark.json`; the evaluation prompts remain held out. GPU gains must be
measured on your GPU. See [`docs/performance.md`](../../docs/performance.md) for the
before/after benchmark and the remaining hybrid-cache limitation.

If required runtime dependencies are missing, the direct runners can install only those dependencies and restart themselves. The repository package itself is never installed.

## CPU test with Docker Compose

Run the full canonical CPU benchmark with:

```bash
docker compose --profile cpu run --rm test-cpu
```

The service uses CPU-only PyTorch 2.10, downloads/reuses the checksum-verified prepared artifacts, runs Normal + all 14 speculative methods in float32, and writes:

```text
cpu-reports/index.html
cpu-reports/report.html
cpu-reports/benchmark.json
```

Artifacts are cached in `cpu-artifacts/` and the Hugging Face model cache in `hf-cache/`.

Useful environment controls:

```text
CPU_THREADS=2
CPU_TOKENS=24
CPU_REPEATS=3
CPU_PROMPT_LIMIT=6
CPU_CALIBRATION_TOKENS=8
CPU_CALIBRATION_PROMPT_LIMIT=3
```

PowerShell smoke-sized example:

```powershell
$env:CPU_TOKENS="8"
$env:CPU_REPEATS="1"
$env:CPU_PROMPT_LIMIT="1"
docker compose --profile cpu run --rm test-cpu
```

See [`docs/cpu.md`](../../docs/cpu.md).

## GPU test with Docker Compose

Run the full GPU benchmark with:

```bash
docker compose --profile gpu run --rm test-gpu
```

Prerequisites:

- NVIDIA GPU + recent NVIDIA driver;
- Docker;
- NVIDIA Container Toolkit configured for Docker;
- Docker Compose v2 with GPU support.

The service does **not** silently fall back to CPU. It checks `torch.cuda.is_available()`, detected GPU(s), memory and compute capability, PyTorch/CUDA/cuDNN versions, and executes a real FP16 CUDA matrix multiplication before benchmarking.

GPU outputs:

```text
gpu-reports/index.html
gpu-reports/report.html
gpu-reports/benchmark.json
```

Artifacts are cached in `gpu-artifacts/`.

Default target dtype is FP16:

```text
LFM_GPU_DTYPE=float16
```

Supported values are `float16`, `bfloat16`, and `float32`.

The CUDA runtime moves the **LFM target/verifier and DFlash drafter** to GPU. Small MOBS/DSpark/Parareal routing remains CPU/NumPy so the selection logic stays aligned with the CPU implementation; host/device transfer cost is included in wall-clock measurements.

See [`docs/gpu.md`](../../docs/gpu.md).

## CPU vs GPU

Use the two matched surfaces independently:

```bash
docker compose --profile cpu run --rm test-cpu
docker compose --profile gpu run --rm test-gpu
```

CPU results live in `cpu-reports/`; GPU results live in `gpu-reports/`. Do not treat CPU and GPU rankings as one experiment. Compare absolute throughput only when prompts, tokens, repeats, artifacts, and benchmark settings are matched.

## The 14 speculative methods

| # | Method | Core mechanism | Guidance cost |
|---:|---|---|---|
| 01 | DFlash | Parallel block argmax | parallel draft + verify |
| 02 | DFlash2 | Top-k predecessor-aware dynamic programming | O(BK²) |
| 03 | DFlash3-MOBS | Middle-out bidirectional selection | O(BK) |
| 04 | DFlash4-JUMP-MOBS | Sparse jump anchors + gap filling | O(BK + JK) + jump pass |
| 05 | DFlash5-FUSED-JUMP | Fused sparse residual anchors | O(BK + JKR) |
| 06 | DFlash6-Boltzmann | Deterministic confidence-adaptive exploration | O(BK) |
| 07 | DFlash6-BMOBS | Boltzmann middle anchor + MOBS | O(BK) |
| 08 | DFlash7-ACT | Adaptive verifier-suffix trimming | O(B) routing |
| 09 | V9 DSpark-Lite | Low-rank Markov correction + survival gate | O(BK × rank) |
| 10 | V10 Advanced Boltzmann | Sparse uncertainty routing | sparse O(BK) |
| 11 | V11 Boltzmann-Gated MOBS | Uncertainty-gated sparse MOBS | bounded O(BK) |
| 12 | V12 PARAREAL | Parallel affine fine-minus-coarse residual correction | O(RBKD) |
| 13 | **V13 MinOp** | **V10 policy with fused Torch top-2 + one-slot budget** | **O(B) routing after top-2** |
| 14 | **V14 Simple PARAREAL** | **Three-coefficient fine-gap estimator + one residual update** | **O(B) scalar correction** |

Normal autoregressive LFM2.5 is method `00` and defines the exact reference and `1.000×` speed baseline inside each matched run.

## V13 MinOp

V13 keeps the V10 decision policy while removing avoidable top-k plumbing:

```text
context
  │
  ▼
DFlash drafter
  │
  ├─ full logits stay in Torch
  └─ torch.topk(k=2)
       │
       ▼
  only B×2 IDs/scores
       │
       ▼
least-confident eligible slot only
       │
       ├─ V10 two-way decision
       └─ all other slots = top-1
       │
       ▼
LFM2.5 exact verify
```

V13 deliberately reuses the configuration selected for V10. This makes the V10→V13 comparison primarily an implementation/operation-cost experiment.

## V14 Simple PARAREAL

V14 compresses the Parareal state to the signed top1-top2 gap:

```text
G = draft_top1_logit - draft_top2_logit
F = target_logit(draft_top1) - target_logit(draft_top2)   # preparation only
```

It fits only three coefficients:

```text
F_hat = a + b·G + c·normalized_position
```

and performs one update:

```text
gap_1 = G + damping · (F_hat - G)
```

At inference, at most one position may switch from draft top-1 to draft top-2. The estimator is closed-form ridge regression; there is no neural correction model and no target-model call beyond the normal authoritative verifier.

See [`docs/version13-14.md`](../../docs/version13-14.md).

## Benchmark discipline

The following protocol describes the canonical LFM All-14 track, not the experimental Qwen V15 runner.

1. **One target model:** LFM2.5-350M-Base.
2. **Held-out benchmark prompts:** benchmark prompts are not used to fit V12 or V14.
3. **Separate calibration prompts:** ACT, V9, V10 and V11 calibrate outside the benchmark workload; V13 reuses V10.
4. **Rotated execution order:** method order changes across prompt/repeat combinations.
5. **Exactness gate:** all 15 paths must reproduce normal greedy output for the same backend/dtype.
6. **No result cherry-picking:** negative speedups are retained.
7. **Matched runtime:** comparisons are valid inside a matched CPU run or inside a matched GPU run. Do not mix the two rankings as if they were one experiment.

See [`docs/reproducibility.md`](../../docs/reproducibility.md).

## Repository layout

```text
Dockerfile.cpu                              zero-install CPU image
Dockerfile.gpu                              zero-install CUDA image
docker-compose.yml                          test-cpu + test-gpu profiles
run_cpu.py                                  zero-install CPU runner
run_gpu.py                                  zero-install GPU runner + artifact downloader
run_qwen_v15.py                             experimental Qwen GPU benchmark
src/dflash_mini_lab/lfm_runtime.py          CPU LFM2.5 reference runtime
src/dflash_mini_lab/lfm_gpu_runtime.py      CUDA target + DFlash drafter runtime
src/dflash_mini_lab/lfm_gpu_check.py        CUDA capability/matmul verification
src/dflash_mini_lab/lfm_gpu_benchmark.py    GPU All-14 benchmark entrypoint
src/dflash_mini_lab/lfm_all14_benchmark.py  canonical All-14 method/report logic
src/dflash_mini_lab/v13_minop.py            V13 MinOp
src/dflash_mini_lab/v14_simple_parareal.py  V14 scalar Parareal
docs/cpu.md                                 CPU local protocol
docs/gpu.md                                 GPU local protocol
.github/workflows/publish-artifacts.yml      persistent prepared-artifact release
.github/workflows/lfm-real-benchmark.yml     canonical CPU evidence workflow
```

## References

- Jian Chen, Yesheng Liang, Zhijian Liu. **DFlash: Block Diffusion for Flash Speculative Decoding.** arXiv:2602.06036, 2026.
- Official DFlash project: https://github.com/z-lab/dflash
- Vahid Tavakkoli et al. **Parareal Contribution to Speeding-Up the Solving of Nonlinear Ordinary Differential Equations on Parallel/Multi-Core Platforms for Sensing Systems.** The coarse/fine residual-correction principle motivates V12 and V14; these decoding variants are adaptations rather than claims of mathematical equivalence to the ODE solver.
- LiquidAI LFM2.5 model family.

## License

MIT.


