<div align="center">

# DFlash Mini Lab

**Hardware-calibrated prefix-survival speculative decoding for hybrid-state language models**

[![Release](https://img.shields.io/github/v/release/vtavakkoli/DFlash-Mini-Lab?filter=v*&color=881337&label=release)](https://github.com/vtavakkoli/DFlash-Mini-Lab/releases)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25730956-7C3AED)](https://doi.org/10.5281/zenodo.25730956)
[![Verification](https://github.com/vtavakkoli/DFlash-Mini-Lab/actions/workflows/verification-tests.yml/badge.svg)](https://github.com/vtavakkoli/DFlash-Mini-Lab/actions/workflows/verification-tests.yml)
[![Pages](https://github.com/vtavakkoli/DFlash-Mini-Lab/actions/workflows/pages.yml/badge.svg)](https://vtavakkoli.github.io/DFlash-Mini-Lab/)
[![License](https://img.shields.io/badge/license-Non--commercial%20research-7C3AED)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-DC2626)](https://www.python.org/)
[![Reproducibility](https://img.shields.io/badge/evidence-ID%20audited-DB2777)](evidence/v27.2/README.md)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/DFlash-Mini-Lab/blob/main/notebooks/DFlash-V274-Colab-Final-Validation.ipynb)

[**Research dashboard**](https://vtavakkoli.github.io/DFlash-Mini-Lab/) · [**Get started**](#quick-start) · [**Evidence and audit**](evidence/v27.2/README.md) · [**Release & citation**](docs/releases.md) · [**Commercial licensing**](docs/licensing.md) · [**Earlier experiments**](docs/history/README-v1.6.2.md)

</div>

## Overview

DFlash Mini Lab is an independent research laboratory for speculative decoding, hybrid recurrent/attention cache verification, and the cost of accepting or rejecting a draft. It is not an official implementation of the DFlash paper. The final research track is **V27.2**, built on V26 transactional verification and V27 learned prefix-survival prediction.

The lab tests three verification routes: sequential greedy execution, full-block verification with replay on rejection, and recurrent-prefix checkpoint recovery. A hardware-calibrated controller chooses a route and proposal horizon using measurable costs and predicted consecutive-prefix survival. Local retrieval and learned proposals are evaluated separately.

## License and commercial use

**Free for non-commercial research and education. Commercial use requires a separate paid written license.** See the [full research license](LICENSE), [commercial licensing guide](docs/licensing.md), and [prior-release notice](NOTICE.md). Previously MIT-licensed material retains its existing permissions.

## Latest audited results

**Qwen/Qwen3.5-2B · NVIDIA A30 · FP32 · V27.2 pilot · EOS-aware actual generation**

| Evaluation | Evidence | Speedup vs cached raw greedy |
|---|---:|---:|
| FastEval | 50/50 requests, 35/50 correct (same as greedy) | 1.048× hybrid |
| Generation | 10/10 prompts, exact reference IDs | 1.058× hybrid |
| Long-form | 4/4 prompts, exact reference IDs | 1.105× hybrid |
| Generation prompt lookup, width 8 | Same verifier, exact | **1.351×** |
| Long-form prompt lookup, width 32 | Same verifier, exact | **1.182×** |

All 558 supported method/request pairs (including oracle diagnostics) and 2,010 verification-profile transactions passed the recorded token-ID checks. Actual workloads cover **64 requests and 7,191 generated reference IDs**.

### Controlled checkpoint-recovery experiment

| Width 32, partial rejection | Full replay | Prefix checkpoint |
|---|---:|---:|
| Accepted draft tokens | 708 | 708 |
| Proposed draft tokens | 1,356 | 1,356 |
| Target calls | 822 | **66** |
| Replayed tokens | 756 | **0** |
| Speedup | 0.896× | **7.613×** |

The perfect-future oracle reaches **15.818×** with width 32. Both oracle numbers are diagnostic ceilings—not deployed or learned predictor performance. A previous EOS-disabled repetition-heavy V27.1 run reached 3.379× (raw greedy), a different protocol. Do not combine these results into a general-purpose acceleration claim.

The pilot is small, single-seed and single-hardware. Prompt lookup still outperforms the hybrid. Full independent generation/long-form confirmation, additional seeds, external serving engines and other target models remain open. Native Hugging Face assisted-generation modes were unsupported for this stateful target; they are not counted as successful comparisons.

## Quick start

Clone the **versioned research release** once its release workflow has published it:

```bash
git clone --branch v27.2.1 --depth 1 https://github.com/vtavakkoli/DFlash-Mini-Lab.git
cd DFlash-Mini-Lab
```

For current development, clone without `--branch`. All commands run from the repository root. Use your existing compatible LRZ environment, or prepare Python 3.12 with PyTorch 2.10.0 for your installed CUDA runtime, Transformers 5.16.1 and NumPy 2.3.5. Triton and CUDA support are required for native checkpoint paths; no external weights are included.

### Reproduce the exported results without a GPU

```bash
python evidence/v27.2/audit_pilot.py evidence/v27.2/pilot_audit_inputs.zip --out audit-reproduced/v27.2
python evidence/v27.1/audit_results.py evidence/v27.1/legacy_audit_inputs.zip --out audit-reproduced/v27.1
python scripts/check_evidence.py
```

### Plan a CUDA smoke test before allocating GPUs

```bash
python run_qwen_v272_all.py --stage smoke --models 2b --gpus auto --dtype float32 --dry-run
```

### Run the smoke test

```bash
mkdir -p logs
RUN=logs/v272-smoke-$(date +%Y%m%d-%H%M%S)
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -u run_qwen_v272_all.py --stage smoke --models 2b \
  --gpus auto --dtype float32 --output-dir "$RUN" > "$RUN-launch.log" 2>&1 &
watch -n 15 "python check_qwen_v272_results.py '$RUN'"
```

Only idle **allocated, visible** GPUs are scheduled. For offline execution, use `HF_HUB_OFFLINE=1` after caching all models. Use `--stage pilot` only after smoke succeeds; full multi-seed/multi-model evaluation is expensive and is not required for offline audits. See [the reproduction guide](docs/v272.md) for precise settings and limitations.

**Experimental extension:** [V27.3 matched recurrent-recovery ablation](docs/v273.md) adds EOS-aware fixed-cap lookup with/without checkpointing, same-kernel replay controls, chunked record memory profiling, precision-matched order repetitions, and an optional external vLLM comparator. No new GPU result or archived release is claimed.

**Independent validation campaign:** [V27.4 budgeted recovery and scientific validation](docs/v274.md) adds a single staged eight-GPU launcher, calibration-only chunk scheduling, precision diagnostics, matched external controls and raw-ID evidence reporting. Results are not yet established.

**Colab validation:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vtavakkoli/DFlash-Mini-Lab/blob/main/notebooks/DFlash-V274-Colab-Final-Validation.ipynb) — Run the remaining V27.4 benchmarks with a CUDA GPU (A100 or L4 recommended; T4 for FP32). The notebook uses an isolated Python 3.12 environment (via uv), defaults to 60-minute resumable sessions with an eight-minute export reserve, saves per-request results to Drive, and automatically exports a ZIP. Re-run the notebook for the next hour on compatible hardware; unexpected Colab termination may prevent the browser download, but previously saved requests remain in Drive. External vLLM and DRAM probes are conditional on runtime support.

### Earlier LFM2.5 track

The CPU and GPU direct runners remain supported and retain their checksum-verified frozen [LFM auxiliary artifact release](https://github.com/vtavakkoli/DFlash-Mini-Lab/releases/tag/lfm25-all14-artifacts-v1).

```bash
python run_cpu.py --smoke
python run_gpu.py --smoke
```

See [CPU](docs/cpu.md), [GPU](docs/gpu.md), [mechanisms](docs/algorithm.md), and the [historical documentation](docs/history/README-v1.6.2.md).

## Repository map

| Path | Purpose |
|---|---|
| [`experiments/qwen/`](experiments/qwen/) | Research implementations V15–V27.2, including predictor training, verification, profiling and scheduling |
| [`src/dflash_mini_lab/`](src/dflash_mini_lab/) | Original installable LFM/CPU/GPU research package |
| Root `run_qwen_*.py` / `check_qwen_*.py` | Lightweight compatibility launchers; previous cluster commands still work |
| [`evidence/v27.2/`](evidence/v27.2/) | Audited final pilot CSV, anonymized inputs and independent replay audit |
| [`evidence/v27.1/`](evidence/v27.1/) | Earlier fixed-length development screen, separately scoped |
| [`tests/`](tests/) | Regression tests |
| [`docs/`](docs/) · [`site/`](site/) | Guides, historical notes and accessible research dashboard source |
| [`.github/workflows/`](.github/workflows/) | CPU verification, direct-runner checks, static Pages, versioned releases and manual legacy benchmark |

The research implementations have moved out of the repository root. Python callers should import internal Qwen modules via `experiments.qwen`; launchers and the trainer entrypoint keep their old command paths.

## Research and development team

| Contributor | Role |
|---|---|
| **Vahid Tavakkoli** | Project lead and maintainer |
| **Kabeh Mohsenzadegan** | Programmer (software development) |

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for contributor credits.

## Citation and archival

**Zenodo archive DOI:** [10.5281/zenodo.25730956](https://doi.org/10.5281/zenodo.25730956). Cite the archived software version recorded on Zenodo, or the exact Git tag used in your experiments. See [CITATION.cff](CITATION.cff). The [release workflow](.github/workflows/release.yml) validates version metadata and evidence, then publishes a new immutable-by-policy semantic-version release. Zenodo automatically archives **new published GitHub releases after this repository is enabled in the owner's Zenodo GitHub integration**. For subsequent releases, verify the newly assigned version-specific DOI before citing it. See [release and DOI instructions](docs/releases.md).

[Non-Commercial Research and Paid Commercial License](LICENSE) · [Commercial licensing](docs/licensing.md) · Maintained by Vahid Tavakkoli.
