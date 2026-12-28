"""Compatibility entrypoint; implementation: experiments.qwen.check_qwen_v271_results."""
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("experiments.qwen.check_qwen_v271_results", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("experiments.qwen.check_qwen_v271_results")
