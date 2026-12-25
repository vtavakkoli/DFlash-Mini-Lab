"""One resident model per visible CUDA device, with ordered host-only results."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
import multiprocessing as mp
import os

from .lfm_gpu_runtime import LfmGpuRuntime


def device_indices(selection, count):
    if selection == "all":
        devices = list(range(count))
    elif selection is None:
        devices = [int(os.getenv("CUDA_DEVICE", "0"))]
    else:
        devices = [int(x) for x in selection.split(",")]
    if not devices or len(set(devices)) != len(devices) or any(i < 0 or i >= count for i in devices):
        raise ValueError(f"--gpus requires unique visible CUDA indices in 0..{count - 1}")
    return devices


def _load(args, device):
    return LfmGpuRuntime(args.aux, args.dspark, cpu_threads=args.cpu_threads,
                         dtype=args.dtype, cuda_device=device)


def _init_worker(args, device):
    global _runtime
    _runtime = _load(args, device)
    return _runtime.device_info


def _invoke(fn, job, shared):
    return fn(_runtime, job, *shared)


class Workers:
    """Rank zero works locally. Each other rank owns a dedicated spawned process."""

    def __init__(self, runtime, executors):
        self.runtime = runtime
        self.executors = executors
        self.size = 1 + len(executors)

    def map(self, fn, jobs, *shared):
        results = [None] * len(jobs)
        pending = {}
        for i, job in enumerate(jobs):
            rank = i % self.size
            if rank:
                pending[i] = self.executors[rank - 1].submit(_invoke, fn, job, shared)
        for i in range(0, len(jobs), self.size):
            results[i] = fn(self.runtime, jobs[i], *shared)
        for i, future in pending.items():
            results[i] = future.result()
        return results


@contextmanager
def replicas(args, devices):
    # CUDA_VISIBLE_DEVICES may be a scheduler-provided list of IDs or UUIDs.
    # Leave it intact; use only process-local logical indices.
    with ExitStack() as stack:
        pools = []
        loading = []
        for device in devices[1:]:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")))
            pools.append(pool)
            loading.append(pool.submit(_init_worker, args, device))
        runtime = _load(args, devices[0])
        infos = [runtime.device_info] + [f.result() for f in loading]
        if [d["device_index"] for d in infos] != devices or any(d["target_dtype"] != args.dtype for d in infos):
            raise RuntimeError("CUDA replica device or dtype differs from the requested configuration")
        yield runtime, Workers(runtime, pools) if pools else None, infos
