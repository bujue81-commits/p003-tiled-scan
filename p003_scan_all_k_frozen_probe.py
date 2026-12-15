"""Read-only scan parity/timing on the existing, strictly verified PHerc0332 fit."""
import argparse
import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import torch

from p003_scan_all_k_contract import candidate_ordered

SOURCE="d8f224789bee995f4f7ed9dfb4b5189dbc72041d"


class Scan:
    """One frozen scan owns one cache; never reuse the object across scans."""
    def __init__(self, model, lower, kmax, n, tile, details):
        self.model,self.lower,self.kmax,self.n,self.tile=model,lower,kmax,n,tile
        self.details=details
        self.parts=[]
        self.all_k=None
        self.offset=0

    def get_native_log_gaps(self,k,th,z):
        count=k.numel()//self.n
        if self.details:
            ks=torch.arange(self.offset+1,self.offset+count+1,device=k.device)
            if not (torch.equal(k,ks.repeat_interleave(self.n)) and
                torch.equal(th,th[:self.n].repeat(count)) and torch.equal(z,z[:self.n].repeat(count))):
                raise RuntimeError("unexpected scan ordering")
        if not self.tile:
            a=self.model.get_native_log_gaps(k,th,z)
        else:
            if self.all_k is None:
                g,_,_,truncate=self.model._get_transform_parts()
                if truncate is not None:
                    raise RuntimeError("truncated transforms unsupported")
                ks=torch.arange(1,self.kmax+1,device=k.device)
                self.all_k=candidate_ordered(g,self.lower,ks,th[:self.n],z[:self.n],self.tile)
                if self.details:
                    self.coords=(th[:self.n].clone(),z[:self.n].clone())
            if self.details and (not torch.equal(self.coords[0],th[:self.n]) or
                                 not torch.equal(self.coords[1],z[:self.n])):
                raise RuntimeError("coords changed between winding chunks")
            a=self.all_k[self.offset:self.offset+count].reshape(-1)
        self.offset+=count
        if self.details:
            self.parts.append(a)
        return a


def expose_raw(stage, cpu):
    # Same production scan body, except optional CPU synchronization removal
    # and extra raw output. Never run an unpinned file or a training loop.
    node=ast.parse(inspect.getsource(stage.build_dilated_scan)).body[0]
    sync=ast.dump(ast.parse("torch.cuda.synchronize()").body[0])
    found=sum(ast.dump(n)==sync for n in node.body)
    if found!=2 or not isinstance(node.body[-1],ast.Return):
        raise RuntimeError("unexpected baseline scan")
    if cpu:
        node.body=[n for n in node.body if ast.dump(n)!=sync]
    node.returns=None
    node.body[-1].value.elts.insert(0,ast.Name(id="scores",ctx=ast.Load()))
    env=dict(vars(stage))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 "frozen baseline scan","exec"),env)
    return env[node.name]


def compare(a,b):
    if a is None or b is None:
        return {"exact":a is None and b is None, "different_values":None, "max_abs":None}
    if a.shape!=b.shape:
        return {"exact":False,"different_values":None,"max_abs":None}
    a,b=a.to(torch.float64),b.to(torch.float64)
    return dict(exact=torch.equal(a,b),different_values=int((a!=b).sum()),
        max_abs=float((a-b).abs().max()) if a.numel() else 0.0)


@torch.no_grad()
def run(model,cfg,ck,stage,ev,lower,options):
    device=model.device
    is_cpu=device.type=="cpu"
    def sync():
        if not is_cpu:
            torch.cuda.synchronize(device)
    if is_cpu:
        torch.set_num_threads(1)
    kmax=int(cfg["shell_outer_winding_idx"])-2
    sampler=ev.GeneralScrollSamplers(kmax,int(ck["z_begin"]),int(ck["z_end"])-1,
            int(cfg["sample_count_minimum_spacing_independent_samples"]),device,
            k_groups=kmax,n_theta=64,n_z_cells=128)
    threshold=math.log(float(cfg["dense_min_spacing_d_min_wv"]))
    dims=(26,34) if options.small else (128,256)
    points=math.prod(dims)
    capture=expose_raw(stage,is_cpu)

    def check_run(tile):
        proxy=Scan(model,lower,kmax,points,tile,True)
        raw,dil,_=capture(proxy,sampler,threshold,*dims)
        native=torch.cat(proxy.parts)
        p=stage.CompactDilatedScanProposal(sampler,dil,.75)
        return {"native":native,"active_mask":native<threshold,"raw":raw,"dilated":dil,
                **{v:getattr(p,v) for v in ("h","q","w_table","active_cells","active_cdf")},
                "draw":p.sample(torch.Generator(device=device).manual_seed(629387))}
    base=check_run(0)
    baserep=check_run(0)
    cand=check_run(options.tile)
    def details(u,v):
        fields={k:compare(u[k],v[k]) for k in u if k!="draw"}
        fields.update({f"draw_{k}":compare(a,b) for k,a,b in zip(("k","theta","z","weight"),u["draw"],v["draw"])})
        return fields
    repeat,contrast=details(base,baserep),details(base,cand)
    exact=all(x["exact"] for x in contrast.values())
    baseline_stable=all(x["exact"] for x in repeat.values())
    del base,baserep,cand
    def call(tile):
        proxy=Scan(model,lower,kmax,points,tile,False)
        if is_cpu:
            _,dil,_=capture(proxy,sampler,threshold,*dims)
        else:
            dil,_=stage.build_dilated_scan(proxy,sampler,threshold,*dims)
        return stage.CompactDilatedScanProposal(sampler,dil,.75)
    for a in (0,options.tile):
        for _ in range(2):
            call(a)
    time_rows={0:[],options.tile:[]}
    peaks={0:[],options.tile:[]}
    for i in range(options.repeats):
        for a in ((0,options.tile) if i%2==0 else (options.tile,0)):
            sync()
            if not is_cpu:
                start_mem=torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            t0=perf_counter()
            proposal=call(a)
            sync()
            time_rows[a].append((perf_counter()-t0)*1e3)
            if not is_cpu:
                peaks[a].append(torch.cuda.max_memory_allocated(device)-start_mem)
            del proposal
    return dict(scope="read-only scan plus proposal; no training, L2 scoring or CT", device=device.type,
        gpu=None if is_cpu else torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
        n_windings=kmax,grid=dims,tile=options.tile,repeats=options.repeats,
        baseline_repeat=repeat,baseline_vs_tiled=contrast,
        exact_comparison=exact,baseline_stable=baseline_stable,
        parity_pass=exact and baseline_stable,
        baseline_ms=time_rows[0],tiled_ms=time_rows[options.tile],
        baseline_median_ms=statistics.median(time_rows[0]),tiled_median_ms=statistics.median(time_rows[options.tile]),
        baseline_peak_extra_bytes=peaks[0],tiled_peak_extra_bytes=peaks[options.tile])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--villa",type=Path,required=True,help="existing villa git checkout with pinned objects")
    p.add_argument("--ckpt-dir",type=Path,required=True,help="already authorized public fit; no download")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--tile",type=int,default=1024)
    p.add_argument("--small",action="store_true")
    a=p.parse_args()
    if not __debug__ or not 2<=a.repeats<=30 or not 32<=a.tile<=8192:
        raise ValueError("invalid repeat/tile settings or Python -O")
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU result")
    import p003_pherc0332_gpu_eval as ev
    import p003_pherc0332_stage5 as stage
    if ev.SRC_COMMIT != SOURCE:
        raise RuntimeError("unexpected villa source pin")
    bundle,model,cfg,_,digest,ck=ev.load_real_pherc0332(a.villa,a.ckpt_dir,torch.device(a.device))
    try:
        from gap_parameterization import lower_bounded_gap
        check_hash=lambda: digest(model.state_dict(),ck.get("frozen_epochs",()),int(ck["z_begin"]),int(ck["z_end"]))
        before=check_hash()
        if before!=ev.MODEL_SHA:
            raise RuntimeError("pinned model state mismatch after loading")
        out=run(model,cfg,ck,stage,ev,lower_bounded_gap,a)
        if before!=check_hash():
            raise RuntimeError("model state changed")
        out["checkpoint_sha256"]=ev.CKPT_SHA
        out["model_state_unchanged"]=True
        out["source_commit"]=SOURCE
        print(json.dumps(out,indent=2,allow_nan=False))
    finally:
        bundle.cleanup()


if __name__=="__main__":
    main()
