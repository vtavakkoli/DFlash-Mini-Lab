"""Compatibility entrypoint; implementation: experiments.qwen.run_qwen_v27."""
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("experiments.qwen.run_qwen_v27", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("experiments.qwen.run_qwen_v27")
