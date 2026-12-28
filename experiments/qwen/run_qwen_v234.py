"""V23.4: per-tile individual top-K sparse spectral drafter.

Matched dense, fixed DCT, structured adaptive DCT, weight-PCA and activation
controls are independently fine-tuned from the same dense initialization.
Sparse training uses COO autograd; frozen evaluation uses CSR or explicit COO
fallback without reconstructing the original dense matrix.
"""
import copy
from experiments.qwen.qwen_v21_latent import make_model
from experiments.qwen.qwen_v234_sparse import spectralize_sparse,index_storage_bytes
from experiments.qwen.qwen_v23_spectral import compression_report
from experiments.qwen.run_qwen_v23_adaptive import Experiment as AdaptiveExperiment,METHODS,model_for
from experiments.qwen.run_qwen_v21 import main as shared_main


class Experiment(AdaptiveExperiment):
    primary="v23_4"
    description=__doc__
    schema="v23-sparse-1"
    methods=dict(METHODS,v23_4="sparse")

    @staticmethod
    def add_args(p):
        AdaptiveExperiment.add_args(p)
        p.add_argument("--sparse-backend",choices=["auto","csr","coo"],default="auto")

    @staticmethod
    def validate_args(p,a):
        AdaptiveExperiment.validate_args(p,a)
        try:
            index_storage_bytes(a.spectral_block)
        except ValueError as exc:
            p.error(str(exc))

    @staticmethod
    def build_model(name,architecture,config,a,frozen=False,initialize=True,source=None,power=None):
        if name!="sparse":
            return model_for(name,architecture,config,frozen,initialize,source,power)
        net=make_model(**architecture) if source is None else copy.deepcopy(source)
        return spectralize_sparse(net,config,a.sparse_backend,frozen=frozen,initialize=initialize)

    @classmethod
    def add_summary(cls,summary):
        super().add_summary(summary)
        v=summary["v23_4"]
        v["speedup_vs_v23_2"]=v["speedup"]/summary["v23_2"]["speedup"]
        v["eligible_for_sparse_speedup_claim"]=bool(v["eligible_for_spectral_speedup_claim"]
            and summary["v23_2"]["all_exact"] and v["speedup_vs_v23_2"]>1)

    @staticmethod
    def runtime_metadata(nets):
        # Record actual backend(s) on the evaluation GPU, including a
        # possible fallback, not merely the device used during training.
        return {"v23_4":compression_report(nets["sparse"])}


if __name__=="__main__":
    shared_main(Experiment())
