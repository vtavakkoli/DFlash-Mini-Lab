"""Compatibility entrypoint for experiments.qwen.run_qwen_v273_all."""
import runpy
if __name__=="__main__":
    runpy.run_module("experiments.qwen.run_qwen_v273_all",run_name="__main__")
