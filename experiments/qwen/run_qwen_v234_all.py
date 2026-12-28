"""Train V23.4 plus matched spectral controls; evaluate on idle allocated GPUs."""
from experiments.qwen.run_qwen_v20_v21_all import main
from experiments.qwen.run_qwen_v23_adaptive_all import add_args as adaptive_args,make_tasks as adaptive_tasks


def add_args(p):
    adaptive_args(p)
    p.add_argument("--sparse-backend",choices=["auto","csr","coo"],default="auto")


def make_tasks(a,folder):
    return adaptive_tasks(a,folder,"v23_4","run_qwen_v234.py",["--sparse-backend",a.sparse_backend])


if __name__=="__main__":
    main(make_tasks,"v23_4",__doc__,add_args)
