"""Structured adaptive spectral bases, estimated on training data only.

Top-K DCT axes keep a regular reduced matrix. The unrestricted per-tile
top-K energy is also measured as an oracle *diagnostic*, not executed as
a sparse kernel. Learned bases use orthogonal weight-PCA; the activation
variant weights spectral energy by measured training input second moments.
"""
from experiments.qwen.qwen_v23_spectral import dct_rows,layout,replace_linear


def choose_axes(scores,rank_in,rank_out,iterations=3):
    """Alternating top-K row/column selection of a shared rectangular support."""
    nout=len(scores)
    nin=len(scores[0]) if nout else 0
    if not 1<=rank_in<=nin or not 1<=rank_out<=nout or any(len(r)!=nin for r in scores):
        raise ValueError("invalid score matrix/ranks")
    def select(values,k):
        return sorted(sorted(range(len(values)),key=lambda i:(-values[i],i))[:k])
    rows=list(range(nout))
    cols=list(range(nin))
    for _ in range(max(1,iterations)):
        cols=select([sum(scores[r][c] for r in rows) for c in range(nin)],rank_in)
        rows=select([sum(scores[r][c] for c in cols) for r in range(nout)],rank_out)
    return rows,cols


def select_basis(linear,config,rank_out,method,input_power=None):
    import torch
    import torch.nn.functional as F
    b=config.block; ri=config.rank; ro=rank_out
    w=linear.weight.detach().float()
    dev=w.device
    d=layout(linear.in_features,linear.out_features,b,ri,ro)
    tiles=F.pad(w,(0,d["in_pad"],0,d["out_pad"])).reshape(
        d["out_blocks"],b,d["in_blocks"],b).permute(0,2,1,3)
    c=torch.tensor(dct_rows(b,b),device=dev,dtype=torch.float32)
    full=torch.einsum("ab,ghbc,dc->ghad",c,tiles,c)
    squares=full.square()
    total=float(squares.sum())
    oracle=float(squares.flatten(-2).topk(ri*ro,dim=-1).values.sum())
    diagnostics=dict(unrestricted_dct_topk_energy_fraction=oracle/total if total else 1.,
                     method=method)
    if method=="pca":
        def eigen_rows(gram,rank):
            # Small symmetric matrices, training-only, CPU double eigensolve.
            _,vectors=torch.linalg.eigh(gram.double().cpu())
            rows=vectors[:, -rank:].flip(1).T.contiguous()
            # Fix arbitrary signs to make basis serialization reproducible.
            sign=rows.gather(1,rows.abs().argmax(1,keepdim=True)).sign()
            rows=rows*torch.where(sign==0,torch.ones_like(sign),sign)
            return rows.to(device=dev,dtype=torch.float32)
        bi=eigen_rows(torch.einsum("ghij,ghik->jk",tiles,tiles),ri)
        bo=eigen_rows(torch.einsum("ghij,ghkj->ik",tiles,tiles),ro)
        # PCA components are not ordered by physical frequency.
        table=torch.ones((ro,ri),device=dev)
        return bi,bo,table,diagnostics
    if method=="activation":
        if input_power is None or tuple(input_power.shape)!=(d["in_blocks"],b):
            raise ValueError("activation selection requires matching training input power")
        # A diagonal second-moment approximation in DCT coordinates;
        # correlations across input positions/blocks are intentionally ignored.
        score=(squares*input_power.to(dev)[None,:,None,:]).sum((0,1))
    elif method=="adaptive":
        score=squares.sum((0,1))
    else:
        raise ValueError(f"Unknown basis method {method}")
    rows,cols=choose_axes(score.cpu().tolist(),ri,ro)
    row_idx=torch.tensor(rows,device=dev,dtype=torch.long)
    col_idx=torch.tensor(cols,device=dev,dtype=torch.long)
    table=1.+config.frequency_penalty*(row_idx[:,None]+col_idx[None,:]).float()/max(1,2*(b-1))
    diagnostics.update(input_frequencies=cols,output_frequencies=rows,
                       selection_score_fraction=float(score[row_idx[:,None],col_idx].sum())/max(float(score.sum()),1e-20))
    return c[col_idx],c[row_idx],table,diagnostics


def collect_input_power(net,data,device,block,batch_size,examples,seed,steps):
    """DCT input power from the TRAIN split and prior-only draft forwards."""
    import torch
    import torch.nn.functional as F
    c=torch.tensor(dct_rows(block,block),device=device,dtype=torch.float32)
    stats={}
    counts={}
    handles=[]
    def hook(name):
        def accumulate(module,args):
            x=args[0].detach().float()
            width=x.shape[-1]
            tiles=(width+block-1)//block
            x=F.pad(x,(0,tiles*block-width)).reshape(-1,tiles,block)
            coeff=F.linear(x,c)
            value=coeff.square().sum(0)
            stats[name]=stats[name]+value if name in stats else value
            counts[name]=counts.get(name,0)+x.shape[0]
        return accumulate
    for name,layer in (("context",net.context[1]),("vocabulary",net.out)):
        handles.append(layer.register_forward_pre_hook(hook(name)))
    net.eval()
    gen=torch.Generator().manual_seed(seed)
    ix=torch.randperm(len(data["a"]),generator=gen)[:examples]
    try:
        with torch.no_grad():
            for i in range(0,len(ix),batch_size):
                ids=ix[i:i+batch_size]
                net.propose_batch(data["h"][ids].to(device),data["a"][ids].to(device),steps=steps)
    finally:
        for h in handles:
            h.remove()
    return {name:x/counts[name] for name,x in stats.items()}


def spectralize_adaptive(net,config,method,power=None,frozen=False,initialize=True):
    """Same reduced GEMM as V23.0, with serialized non-default bases."""
    for name in ("context","vocabulary"):
        layer=net.context[1] if name=="context" else net.out
        rank_out=config.rank if name=="context" else config.head_output_rank or config.block
        basis=select_basis(layer,config,rank_out,method,
                           None if power is None else power[name]) if initialize else None
        new=replace_linear(layer,config,rank_out,frozen,initialize,basis,persist_basis=True)
        if name=="context":
            net.context[1]=new
        else:
            net.out=new
    return net
