"""Summarize identical CMMLU IDs; never subtract an incomplete sample from a full baseline."""
import argparse
import csv
import itertools
import math
import statistics
from collections import Counter
from pathlib import Path

import kv_cmmlu as cm

def exact_p(b, c):
    """Two-sided exact McNemar/binomial probability for discordant questions."""
    n = b+c
    if n == 0:
        return 1.
    top = math.lgamma(n+1) - n*math.log(2)
    return min(1., 2*math.fsum(math.exp(top-math.lgamma(i+1)-math.lgamma(n-i+1))
                               for i in range(min(b,c)+1)))


def report(out):
    config = cm.read(out/"config.json")
    qs, hist, fp = cm.data()
    done = cm.done_rows(out)
    n = len(done)
    if (config["dataset"] != fp or n!=config["total"] or sorted(done)!=list(range(n))
            or config["model"]!=cm.ops.manifest(cm.WEIGHTS)["source"]):
        raise ValueError(f"数据不一致或仅完成 {n}/{config['total']} 题。请先续测。")
    cfg = cm.Config(**config["kv"])
    rows, responses = [], {m:[] for m in cm.ALL}
    for i in range(n):
        item, (s, j, q) = done[i], qs[i]
        t = item["tokens"]
        if any(int(hist[m][i]["tokens"])!=t for m in hist):
            raise ValueError(f"题目 {i} 和历史输入长度不符。")
        row = dict(i=i,subject=s,row=j,answer=q["Answer"],tokens=t)
        for m in cm.ALL:
            if m in hist:
                pred = hist[m][i]["prediction"]
            else:
                p = item["probs"][m]
                if len(p)!=4 or not math.isclose(sum(p),1.,abs_tol=1e-5):
                    raise ValueError(f"{m} #{i} 的答案概率不合法。")
                pred = cm.base.LABELS[p.index(max(p))]
                row.update({m+"_"+x:v for x,v in zip("ABCD",p)})
                row[m+"_bytes"]=item["sizes"][m]
            row[m]=pred
            responses[m].append(pred)
        row["kivi_K_low_tokens"]=t//cfg.kivi_r*cfg.kivi_r
        row["kivi_V_low_tokens"]=max(0,t-cfg.kivi_r)
        row["ott_grouped_tokens"]=max(0,t-cfg.ott_r)//cfg.group*cfg.group
        rows.append(row)
    write=cm.ops.write_csv
    write(out/"predictions.csv",rows)
    correct = {m:[int(v==r["answer"]) for v,r in zip(pred,rows)] for m,pred in responses.items()}
    subjects = Counter(row["subject"] for row in rows)
    by = {m:Counter(row["subject"] for row,hit in zip(rows,hits) if hit) for m,hits in correct.items()}
    bysub = [dict(subject=s,questions=c,**{m:100*by[m][s]/c for m in cm.ALL}) for s,c in sorted(subjects.items())]
    write(out/"subjects.csv",bysub)
    acc = {m:100*sum(x)/n for m,x in correct.items()}
    timings = {}
    for m in cm.ALL:
        path = out/"profile"/(m+".json")
        if path.exists():
            timings[m]=cm.read(path)
    if timings and len({(r["count"],r["warmup"],r["gpu"]) for r in timings.values()})>1:
        raise ValueError("存在不一致的测时配置")
    baseline = cm.read(cm.ORIG/"summary.json")
    meta = cm.ops.manifest(cm.WEIGHTS)
    probe = cm.read(cm.OLD/"probe.json")
    fields = ["count","mean_forward_ms","mean_end_to_end_ms","p50_forward_ms","p95_forward_ms",
              "cuda_peak_alloc_MiB","cuda_peak_reserved_MiB","cpu_peak_wset_MiB"]
    result = {}
    total_tokens = sum(r["tokens"] for r in rows)
    for m in cm.ALL:
        bf = m=="bf16"
        storage = baseline["storage"] if bf else meta
        old = m if m in hist else "int4"
        size = sum(d["sizes"][m] for d in done.values()) if m in cm.BRANCHES else None
        raw = sum(d["sizes"]["int4_cache"] for d in done.values())
        if raw != 36*8*128*2*2*total_tokens:
            raise ValueError("原始缓存字节数检查失败")
        cache_stats = dict(mean_KV_MiB=size/n/2**20 if size else None,
                           KV_saving_pct=100*(1-size/raw) if size else None,
                           compressed_questions=None, key_nmse=None, value_nmse=None, kv_mse=None)
        if m in ("kivi","ott0","ott"):
            ek,sk,ev,sv = (math.fsum(x["errors"][m][j] for x in done.values()) for j in range(4))
            cache_stats.update(key_nmse=ek/sk, value_nmse=ev/sv,
                               kv_mse=(ek+ev)/(total_tokens*36*8*128*2),
                               compressed_questions=sum(int(r["kivi_K_low_tokens"]>0 or r["kivi_V_low_tokens"]>0)
                                  if m=="kivi" else int(r["ott_grouped_tokens"]>0) for r in rows))
        result[m]=dict(mode=m,n=n,correct=sum(correct[m]),micro_pct=acc[m],
                   macro_pct=statistics.mean(row[m] for row in bysub),
                   accuracy_drop_pp=acc["bf16"]-acc[m],
                   relative_loss_pct=100*(1-acc[m]/acc["bf16"]) if acc["bf16"] else None,
                   file_GiB=storage["weight_file_bytes"]/2**30,
                   compression_ratio=1 if bf else meta["compression_ratio"],bpw=storage["file_bpw"],
                   weight_mse=0 if bf else meta["weight_mse"],weight_nmse=0 if bf else meta["weight_nmse"],
                   local_projection_RE_pct=0 if bf else probe["percent"][old],
                   local_projection_probe_n=probe["questions"], **cache_stats,
                   **{"profile_"+k:timings.get(m,{}).get(k) for k in fields})
    write(out/"comparison.csv", list(result.values()))
    pairs=[]
    for x,y in itertools.combinations(cm.ALL, 2):
        left, right=correct[x],correct[y]
        gained=sum(not a and b for a,b in zip(left,right))
        lost=sum(a and not b for a,b in zip(left,right))
        agree=sum(a==b for a,b in zip(responses[x],responses[y]))
        assert gained-lost==sum(right)-sum(left)
        both=x in timings and y in timings
        sizes=[result[m]["mean_KV_MiB"] for m in (x,y)]
        pairs.append(dict(reference=x, candidate=y, questions=n, corrected=gained, regressed=lost,
                   net=gained-lost, delta_pp=acc[y]-acc[x], same_answer_pct=100*agree/n,
                   paired_exact_p=exact_p(gained,lost),
                   KV_delta_MiB=sizes[1]-sizes[0] if all(sizes) else None,
                   forward_speedup=timings[x]["mean_forward_ms"]/timings[y]["mean_forward_ms"] if both else None))
    write(out/"pairwise.csv",pairs)
    if timings:
        check=[]
        for m, summary in timings.items():
            with (out/"profile"/(m+".csv")).open(encoding="utf-8-sig", newline="") as f:
                measured = list(csv.DictReader(f))
            if len(measured)!=summary["count"]:
                raise ValueError("计时文件不完整")
            for i,r in enumerate(measured):
                if r["subject"]!=rows[i]["subject"] or int(r["row"])!=rows[i]["row"]:
                    raise ValueError("计时题目不匹配")
                check.append(dict(mode=m,i=i,full=rows[i][m],single=r["prediction"],
                                  same=int(r["prediction"]==rows[i][m])))
        write(out/"profile_check.csv",check)
    for m,r in result.items():
        print(m,r["correct"],f"{r['micro_pct']:.4f}%", r["mean_KV_MiB"], r["profile_mean_forward_ms"])
    print("汇总目录",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    report(p.parse_args().directory)
