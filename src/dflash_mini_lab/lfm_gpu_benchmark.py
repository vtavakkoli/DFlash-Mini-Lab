from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from . import lfm_all14_benchmark as all14
from .lfm_gpu_workers import device_indices, replicas
from .lfm_verification import ExactnessError


def _gpu_report(data: dict) -> str:
    report = all14._report_html(data)
    info = data.get("device", {})
    report = report.replace("Canonical LFM2.5 CPU evidence", "LFM2.5 GPU evidence")
    report = report.replace("One target, one CPU protocol", "One target, one GPU protocol")
    old = f"{data['config']['cpu_threads']} CPU threads · {data['config']['dtype']}."
    gpu = (
        f"GPU: {len(data['devices'])} × {info.get('device_name', 'CUDA')} · target {info.get('target_dtype', data['config']['dtype'])} · "
        f"CPU threads per replica {data['config']['cpu_threads']}."
    )
    report = report.replace(old, gpu)
    report = report.replace(
        "Speed claims apply only to the matched LFM2.5 benchmark shown here.",
        "GPU speed claims apply only to this matched CUDA run; the canonical CPU page remains a separate evidence surface.",
    )
    return report


def _attempt(args, devices):
    print(f"Running {args.dtype} on CUDA devices {devices} ({args.cpu_threads} CPU threads per worker)", flush=True)
    with replicas(args, devices) as (runtime, workers, infos):
        data = all14.run(args, runtime=runtime, workers=workers, write_report=False)
    expected = [(i, r) for i in range(data["config"]["prompt_count"]) for r in range(args.repeats)]
    for name in all14.METHODS:
        samples = data["rows"][name]
        if [(r["prompt_index"], r["repeat"]) for r in samples] != expected:
            raise RuntimeError(f"Incomplete or duplicated benchmark rows for {name}")
        for row in samples:
            if not row["exact_match"]:
                raise ExactnessError(
                    f"{name}, GPU {row['gpu_index']}, prompt {row['prompt_index']}, "
                    f"repeat {row['repeat']}, {row['mismatch']}"
                )
    return data, infos


def run(args: argparse.Namespace) -> dict:
    devices = device_indices(getattr(args, "gpus", None), torch.cuda.device_count())
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    attempts = []
    started = time.perf_counter()
    dtypes = [args.dtype]
    if args.dtype != "float32" and not getattr(args, "no_fp32_retry", False):
        dtypes.append("float32")
    for dtype in dtypes:
        attempt = argparse.Namespace(**vars(args))
        attempt.dtype = dtype
        before = time.perf_counter()
        try:
            data, infos = _attempt(attempt, devices)
        except ExactnessError as exc:
            attempts.append(dict(dtype=dtype, error=str(exc), seconds=time.perf_counter() - before))
            diagnostic = out / f"exactness-failure-{dtype}.json"
            diagnostic.write_text(json.dumps(attempts[-1], indent=2) + "\n", encoding="utf-8")
            if dtype == dtypes[-1]:
                raise
            print(f"{dtype} exactness failure: {exc}. Discarding this attempt and restarting all "
                  "methods in strict float32.", flush=True)
        else:
            attempts.append(dict(dtype=dtype, seconds=time.perf_counter() - before))
            break
        # Release the previous runtime after leaving the exception scope.
        gc.collect()
        torch.cuda.empty_cache()

    info = infos[0]
    if len(attempts) > 1:
        print(f"Final report uses {dtype} for every method after the requested {args.dtype} failed.", flush=True)
    data["devices"] = infos
    data["attempts"] = attempts
    data["benchmark_wall_seconds"] = time.perf_counter() - started
    data["config"].update(gpu_indices=devices, requested_dtype=args.dtype, gpu_count=len(devices))
    data["study"] = "LFM2.5 All-14 GPU speculative decoding study"
    data["device"] = info
    data["config"]["backend"] = "cuda"
    data["config"]["gpu_device"] = info.get("device_name")
    data["config"]["gpu_target_dtype"] = info.get("target_dtype", args.dtype)
    data["config"]["gpu_target_and_drafter"] = True
    data["config"]["cpu_guidance"] = True

    (out / "benchmark.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = _gpu_report(data)
    (out / "report.html").write_text(report, encoding="utf-8")
    (out / "index.html").write_text(report, encoding="utf-8")
    return data


def main() -> None:
    p = argparse.ArgumentParser(description="Run Normal + 14 LFM2.5 methods with CUDA target/drafter")
    p.add_argument("--aux", default="lfm-artifacts/lfm_aux.pt")
    p.add_argument("--dspark", default="lfm-artifacts/lfm_dspark.pt")
    p.add_argument("--v12-model", default="lfm-artifacts/v12_parareal.json")
    p.add_argument("--v14-model", default="lfm-artifacts/v14_simple_parareal.json")
    p.add_argument("--prompts", default="real_benchmarks/prompts.json")
    p.add_argument("--calibration-prompts", default="real_benchmarks/calibration_prompts.json")
    p.add_argument("--output-dir", default="gpu-reports")
    p.add_argument("--tokens", type=int, default=int(os.getenv("GPU_TOKENS", "24")))
    p.add_argument("--repeats", type=int, default=int(os.getenv("GPU_REPEATS", "3")))
    p.add_argument("--prompt-limit", type=int, default=int(os.getenv("GPU_PROMPT_LIMIT", "6")))
    p.add_argument("--calibration-tokens", type=int, default=8)
    p.add_argument("--calibration-prompt-limit", type=int, default=3)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--jump-weight", type=float, default=0.5)
    p.add_argument("--fused-weight", type=float, default=1.0)
    p.add_argument("--boltzmann-temperature", type=float, default=0.15)
    p.add_argument("--bmobs-temperature", type=float, default=0.35)
    p.add_argument("--gpus", help="all or comma-separated visible indices, e.g. 0,1. Default: one GPU")
    p.add_argument("--no-fp32-retry", action="store_true", help="Fail on exactness errors without a full strict FP32 retry")
    p.add_argument("--tune", action="store_true", help="Calibrate verification width per method on CUDA")
    p.add_argument("--tuning-repeats", type=int, default=2)
    p.add_argument("--cpu-threads", type=int, default=int(os.getenv("CPU_THREADS", "4")))
    p.add_argument(
        "--dtype",
        default=os.getenv("LFM_GPU_DTYPE", "float16"),
        choices=("float16", "bfloat16", "float32"),
    )
    args = p.parse_args()
    data = run(args)
    print(
        json.dumps(
            {
                "winner": data["winner"],
                "model": data["model"]["id"],
                "devices": data["devices"],
                "attempts": data["attempts"],
                "benchmark_wall_seconds": data["benchmark_wall_seconds"],
                "summary": data["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
