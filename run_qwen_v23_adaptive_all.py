"""Compatibility entrypoint; implementation: experiments.qwen.run_qwen_v23_adaptive_all."""
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("experiments.qwen.run_qwen_v23_adaptive_all", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("experiments.qwen.run_qwen_v23_adaptive_all")
