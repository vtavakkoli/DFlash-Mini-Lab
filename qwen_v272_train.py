"""Compatibility entrypoint; implementation: experiments.qwen.qwen_v272_train."""
import importlib
import runpy
import sys

if __name__ == "__main__":
    runpy.run_module("experiments.qwen.qwen_v272_train", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("experiments.qwen.qwen_v272_train")
