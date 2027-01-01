"""Independent batch=1 timing and peak memory measurements. Use after the accuracy run."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MODES = ("bf16","dq4","int4","int4_cache","kivi","ott0","ott")


def attention_errors(cm, model, tok, labels, cfg, qs, folder):
    """Same Q, K and V across all three branches. Kept separate from latency."""
    import torch
    from kv_methods import LayerCache
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    saved = {}
    hooks = []
    def rotary(module, args, output):
        saved["rope"] = output
    def q_norm(idx, mod, args, result):
        if result.size(1) == 1:
            saved[idx] = result.transpose(1,2)
    from functools import partial
    for idx, block in enumerate(model.model.layers):
        hooks.append(block.self_attn.q_norm.register_forward_hook(partial(q_norm, idx)))
    hooks.append(model.model.rotary_emb.register_forward_hook(rotary))
    modes = ("kivi","ott0","ott")
    records=[]
    try:
        for question, (_,_,q) in enumerate(qs):
            ids = torch.tensor([cm.encode(tok,q)],device="cuda")
            _, buf = cm.single(model,ids,labels,cfg,"int4_cache")
            cos, sin = saved["rope"]
            for idx, raw in buf.layers.items():
                k,v = raw.read()
                query = saved[idx]*cos.unsqueeze(1)+rotate_half(saved[idx])*sin.unsqueeze(1)
                # Group-query attention, identical post-RoPE query for all three caches.
                query = query.reshape(1,k.shape[1],-1,k.shape[-1]).float()
                def attend(keys,values):
                    dot = query @ keys.float().transpose(-1,-2)
                    return (dot/math.sqrt(query.size(-1))).softmax(-1) @ values.float()
                ref = attend(k,v)
                for m in modes:
                    state = LayerCache(m,idx,cfg)
                    state.append(k,v)
                    kh,vh = state.read()
                    dif = attend(kh,vh)-ref
                    records.append((question,idx,m,torch.stack((dif.abs().mean(),dif.square().sum(),
                                    ref.square().sum(),(k.float()-kh).square().sum(),k.float().square().sum(),
                                    (v.float()-vh).square().sum(),v.float().square().sum()))))
    finally:
        for h in hooks:
            h.remove()
    values = torch.stack([r[-1] for r in records]).double().cpu()
    out = []
    for m in modes:
        for layer in [*range(36),"ALL"]:
            mask=[i for i,(_,j,mode,_) in enumerate(records) if mode==m and (layer=="ALL" or layer==j)]
            l1,e,r,ek,nk,ev,nv=values[mask].sum(0).tolist()
            out.append(dict(mode=m,layer=layer,questions=len(qs),attention_mae=l1/len(mask),
                            attention_relative_pct=100*math.sqrt(e/r),key_nmse=ek/nk,value_nmse=ev/nv))
    cm.ops.write_csv(folder/"attention_errors.csv",out)


def profile(args, mode, folder, cfg):
    import psutil
    import torch
    import kv_cmmlu as cm
    from kv_methods import Config, PromptCache
    cfg = Config(**cfg["kv"])
    tok, labels = cm.tokenizer()
    qs = cm.base.read_questions()[0][:args.count]
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if mode == "bf16":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(cm.base.MODEL, dtype=torch.bfloat16, use_kernels=False,
                    local_files_only=True,device_map="auto",max_memory={0:f"{args.gpu}GiB","cpu":"8GiB"}).eval()
    else:
        model = cm.ops.load_quant(cm.WEIGHTS,"dq4" if mode=="dq4" else "int4")
    torch.cuda.synchronize()
    load_s = time.perf_counter()-t0
    def measure(i):
        s,idx,q = qs[i]
        t = time.perf_counter()
        ids = torch.tensor([cm.encode(tok,q)],device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        buf = None
        if mode in cm.BRANCHES:
            buf = PromptCache(mode,cfg)
            cm.call(model,ids[:,:-1],buf,prefill=True)
            logits = cm.call(model,ids[:,-1:],buf,ids.size(1)-1)
        else:
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False,logits_to_keep=1).logits[:, -1]
        torch.cuda.synchronize()
        end = time.perf_counter()
        scores = logits[0,labels].float().cpu()
        choice = cm.base.LABELS[scores.argmax().item()]
        ps = scores.softmax(-1).tolist()
        elapsed = time.perf_counter()-t
        if not all(math.isfinite(p) for p in ps):
            raise ValueError("分数异常")
        return dict(i=i,subject=s,row=idx,prediction=choice,answer=q["Answer"],
                    forward_ms=(end-start)*1000,end_to_end_ms=elapsed*1000,
                    cache_bytes=buf.nbytes() if buf else 0, **dict(zip("ABCD",ps)))
    with torch.inference_mode():
        for i in range(args.warmup):
            measure(i%args.count)
        results = [measure(i) for i in range(args.count)]
    fw = [r["forward_ms"] for r in results]
    report = dict(mode=mode,count=len(fw),warmup=args.warmup,load_s=load_s,
                mean_forward_ms=statistics.mean(fw),p50_forward_ms=statistics.median(fw),
                p95_forward_ms=sorted(fw)[math.ceil(.95*len(fw))-1],
                mean_end_to_end_ms=statistics.mean(r["end_to_end_ms"] for r in results),
                cpu_peak_wset_MiB=psutil.Process().memory_info().peak_wset/2**20,
                cuda_peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,
                cuda_peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                gpu=torch.cuda.get_device_name(),bf16_budget_GiB=args.gpu)
    cm.ops.write_csv(folder/f"{mode}.csv",results)
    if mode == "int4_cache":
        with torch.inference_mode():
            attention_errors(cm, model, tok, labels, cfg, qs, folder)
    cm.ops.write_json(folder/f"{mode}.json",report)
    print(f"{mode} {len(fw)} 题，平均 {statistics.mean(fw):.2f} ms，显存峰值 {report['cuda_peak_alloc_MiB']:.1f} MiB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--gpu",type=int,default=4)
    p.add_argument("--worker",choices=MODES,help=argparse.SUPPRESS)
    a = p.parse_args()
    cfg = json.loads((a.directory/"config.json").read_text("utf-8"))
    if not 1<=a.count<=cfg["total"] or a.warmup<1 or not 1<=a.gpu<=6:
        p.error("检查 count / warmup / gpu")
    folder=a.directory/"profile"
    folder.mkdir(exist_ok=True)
    if a.worker:
        profile(a,a.worker,folder,cfg)
        return
    for mode in MODES:
        file=folder/f"{mode}.json"
        if file.exists():
            old=json.loads(file.read_text("utf-8"))
            if (old["count"],old["warmup"],old["bf16_budget_GiB"])!=(a.count,a.warmup,a.gpu):
                raise ValueError("profile 中已存在其他计时配置，请改用新输出目录")
            continue
        subprocess.run([sys.executable,"-u","-B",str(Path(__file__).resolve()),*sys.argv[1:],
                        "--worker",mode],check=True)
    from kv_report import report
    report(a.directory)


if __name__=="__main__":
    main()
