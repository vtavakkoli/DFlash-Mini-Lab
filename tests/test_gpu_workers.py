import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from dflash_mini_lab import lfm_all14_benchmark as lab
from dflash_mini_lab import lfm_gpu_benchmark as gpu
from dflash_mini_lab import lfm_gpu_workers as workers
from dflash_mini_lab import lfm_showcase
from dflash_mini_lab.lfm_verification import ExactnessError


def test_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7,3")
    assert workers.device_indices(None, 3) == [2]
    assert workers.device_indices("all", 3) == [0, 1, 2]
    assert workers.device_indices("1,0", 3) == [1, 0]
    for selection in ("0,0", "3", "-1", "", "a"):
        with pytest.raises(ValueError):
            workers.device_indices(selection, 3)


def test_act_mismatch_reports_token_and_reuses_reference():
    runtime = SimpleNamespace(encode=lambda p: np.array([1]))
    stats = SimpleNamespace(wall_seconds=1, acceptance_rate=0)
    result = np.array([1, 7]), stats, {"act_mean_verified_drafts_per_block": 1}
    with patch.object(lfm_showcase, "dflash7_decode", return_value=result), \
         patch.object(runtime, "target_logits", create=True, return_value=np.eye(3)[[2]]) as oracle:
        with pytest.raises(ExactnessError, match="prompt 0, generation offset 0, expected ID 2, got 7"):
            lfm_showcase.calibrate_act(runtime, ["test"], tokens=1)
    assert oracle.call_count == 1


def test_fallback_is_whole_run_and_only_for_exactness(tmp_path):
    args = argparse.Namespace(gpus="all", dtype="float16", output_dir=tmp_path, cpu_threads=1)
    info = [{"device_index": i, "target_dtype": "float32"} for i in range(2)]
    def attempt(current, devices):
        assert devices == [0, 1]
        if current.dtype == "float16":
            raise ExactnessError("ACT failed")
        return {"config": {"dtype": current.dtype}}, info

    with patch.object(torch.cuda, "device_count", return_value=2), \
         patch.object(gpu, "_attempt", side_effect=attempt) as run, \
         patch.object(gpu, "_gpu_report", return_value="report"):
        data = gpu.run(args)
        assert args.dtype == "float16" and data["config"]["dtype"] == "float32"
        assert data["config"]["requested_dtype"] == "float16"
        assert [a["dtype"] for a in data["attempts"]] == ["float16", "float32"]
        assert (tmp_path / "exactness-failure-float16.json").is_file()
        assert json.loads((tmp_path / "benchmark.json").read_text()) == data
        args.no_fp32_retry = True
        with pytest.raises(ExactnessError):
            gpu.run(args)
        assert run.call_count == 3
        args.no_fp32_retry = False
        run.side_effect = RuntimeError("CUDA out of memory")
        with pytest.raises(RuntimeError, match="out of memory"):
            gpu.run(args)
        assert run.call_count == 4


class _Tokenizer:
    # Picklable replacement for the fixture's local lambdas.
    def encode(self, text, **kwargs):
        return [1, 3, 5]
    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def _install_tiny(runtime):
    torch.set_num_threads(1)
    workers._runtime = runtime


def test_spawned_calibration_tuning_and_paired_evaluation(runtime, method_options, tmp_path):
    # Exercise the actual process boundary and all 15 paths on two tiny CPU replicas.
    runtime.tokenizer = _Tokenizer()
    runtime.device_info = {"device_index": 0}
    peer = deepcopy(runtime)
    peer.device_info = {"device_index": 1}
    args = argparse.Namespace(
        prompts="real_benchmarks/prompts.json", calibration_prompts="real_benchmarks/calibration_prompts.json",
        prompt_limit=2, calibration_prompt_limit=1, calibration_tokens=2,
        tokens=3, repeats=3, tune=True, tuning_repeats=1, top_k=4, cpu_threads=1, dtype="float32",
        v12_model="unused", v14_model="unused", jump_weight=0.5, fused_weight=1.0,
        boltzmann_temperature=0.15, bmobs_temperature=0.35, output_dir=tmp_path,
    )
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                             initializer=_install_tiny, initargs=(peer,)) as executor, \
         patch.object(lab, "load_linear_model", return_value=method_options["v12_model"]), \
         patch.object(lab, "load_estimator", return_value=method_options["v14_estimator"]):
        data = lab.run(args, runtime=runtime, workers=workers.Workers(runtime, [executor]), write_report=False)
    assert len(data["examples"]) == 2
    assert set(data["selected_settings"]["verify_widths"]) == set(lab.METHODS[1:])
    assert set(data["calibration"]["verify_widths"]["trials"]) == set(lab.METHODS[1:])
    for method in lab.METHODS:
        assert data["summary"][method]["all_exact"]
        assert [(r["prompt_index"], r["repeat"], r["gpu_index"]) for r in data["rows"][method]] == [
            (i, j, (i * 3 + j) % 2) for i in range(2) for j in range(3)
        ]
    json.dumps(data)


def test_full_reference_projects_every_row(runtime):
    from dflash_mini_lab.lfm_gpu_runtime import LfmGpuRuntime

    runtime.device = torch.device("cpu")
    runtime.target.set_attn_implementation("eager")
    ids = np.array([3, 5, 7])
    projected = []
    handle = runtime.target.lm_head.register_forward_pre_hook(
        lambda module, args: projected.append(int(args[0].shape[1])))
    try:
        last = LfmGpuRuntime.reference_last_logits(runtime, ids)
    finally:
        handle.remove()
    assert projected == [len(ids)]
    np.testing.assert_array_equal(last, runtime.target_logits(ids)[-1])


def test_eight_way_assignment_covers_450_measurements(runtime, method_options):
    # Simulate the qlm2 workload, retaining real row assembly and method rotation.
    from concurrent.futures import Future
    from dflash_mini_lab.lfm_benchmark import RealDecodeStats

    class Inline:
        def __init__(self, rank):
            self.peer = SimpleNamespace(encode=runtime.encode, decode=runtime.decode)
            self.peer.device_info = {"device_index": rank}

        def submit(self, invoke, fn, job, shared):
            future = Future()
            future.set_result(fn(self.peer, job, *shared))
            return future

    runtime.device_info = {"device_index": 0}
    def fake(method, replica, ids, tokens, **kwargs):
        return ids, RealDecodeStats(method, tokens, tokens, 0, 0, 0, 1.0), {}
    with patch.object(lab, "_run_method", side_effect=fake), \
         patch.object(lab, "_greedy_reference", side_effect=lambda rt, ids, n: ids):
        rows, summary, _ = lab.benchmark(
            runtime, [str(i) for i in range(6)], tokens=128, repeats=5,
            workers=workers.Workers(runtime, [Inline(i) for i in range(1, 8)]), **method_options)
    assert sum(map(len, rows.values())) == 450
    for name in lab.METHODS:
        assert summary[name]["all_exact"]
        assert [r["gpu_index"] for r in rows[name]] == [i % 8 for i in range(30)]
