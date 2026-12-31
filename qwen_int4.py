"""Qwen3 CMMLU 对照实验。默认 10 题，--full 全量，--help 查看用法。"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import qwen_baseline as base

HERE = Path(__file__).resolve().parent
ALL = ("bf16", "w4a16", "dq4", "int4", "dq8", "int8")
FIELDS = [*base.FIELDS, "forward_ms", "end_to_end_ms"]
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=10, help="固定题序的前 N 题")
    size.add_argument("--full", action="store_true", help="全部 11582 题")
    p.add_argument("--modes", nargs="+", choices=ALL, default=ALL,
                   help="bf16 原始；w4a16 仅权重；dq4/int4 或 dq8/int8 为匹配对照")
    p.add_argument("--work", type=Path, default=HERE/"int4_work", help="量化缓存和实验目录")
    p.add_argument("--tag", default="run1", help="换标签可重新计时，已有同名实验自动续测")
    p.add_argument("--warmup", type=int, default=2, help="各进程计时前的预热次数")
    p.add_argument("--probe", type=int, default=1, help="独立测矩阵误差的题数，默认首题")
    p.add_argument("--gpu-gib", type=int, default=5, help="BF16 模型显存预算，原始基准为 5")
    p.add_argument("--worker", choices=("prepare", "probe", *ALL), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.full:
        a.limit = 11582
    if not 1 <= a.probe <= a.limit <= 11582 or a.warmup < 1 or not 1 <= a.gpu_gib <= 7:
        p.error("需满足 1 <= probe <= limit <= 11582，预热至少 1 次，显存预算 1~7")
    if not a.tag or not all(c.isalnum() or c in "_-" for c in a.tag):
        p.error("标签只接受字母、数字、下划线和连字符")
    a.work = a.work.resolve()
    a.weights = a.work/"w4"
    a.out = a.work/f"{a.tag}_{a.limit}"
    return a


def read(path):
    return json.loads(path.read_text("utf-8"))


def tokenize(tok, question):
    text = tok.apply_chat_template([{"role": "user", "content": base.prompt(question)}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False, return_tensors="pt").to("cuda:0")


def forward(model, inputs):
    return model(**inputs, use_cache=False, logits_to_keep=1).logits


def layer_probe(stats, index, name, op, x):
    """将原始 BF16 输出传给下一层，保证两条路径使用同一份真实输入。"""
    w = ops.original_tensor(index, name+".weight", "cuda")
    ref = torch.nn.functional.linear(x, w)
    del w
    entry = stats.setdefault(name, {})
    entry["ref2"] = entry.get("ref2", 0.) + ref.float().square().sum(dtype=torch.float64).item()
    for mode in ops.MODES:
        diff = op.compute(x, mode).float() - ref.float()
        entry[mode] = entry.get(mode, 0.) + diff.square().sum(dtype=torch.float64).item()
    return ref


def probe(a, tok, questions):
    model = ops.load_quant(a.weights, "w4a16")
    stats, index = {}, ops.source_map()
    for name, module in model.named_modules():
        if isinstance(module, ops.PackedLinear):
            module.forward = partial(layer_probe, stats, index, name, module)
    for _, _, row in questions[:a.probe]:
        forward(model, tokenize(tok, row))
    if len(stats) != 252:
        raise RuntimeError("矩阵误差采样未覆盖所有投影。")
    rows = []
    for name, s in list(stats.items()) + [("ALL", {k: math.fsum(x[k] for x in stats.values())
                                                    for k in ["ref2", *ops.MODES]})]:
        rows.append(dict(layer=name, **{m: 100*math.sqrt(s[m]/max(s["ref2"], 1e-30))
                                        for m in ops.MODES}))
    ops.write_csv(a.out/"layer_relative_error_pct.csv", rows)
    ops.write_json(a.out/"probe.json", dict(questions=a.probe, percent=rows[-1]))
    print(f"同输入矩阵误差（%），{a.probe} 题，252 层：", rows[-1])


def summarize(a, mode, records, meta, peaks, setup):
    n = len(records)
    if not n:
        return
    from collections import Counter
    cnt = Counter(r["subject"] for r in records)
    hits = Counter(r["subject"] for r in records if int(r["correct"]))
    subjects = [dict(subject=s, questions=cnt[s], correct=hits[s],
                     accuracy_pct=100*hits[s]/cnt[s]) for s in sorted(cnt)]
    ops.write_csv(a.out/mode/"subjects.csv", subjects)
    fw = sorted(float(r["forward_ms"]) for r in records)
    e2e = sum(float(r["end_to_end_ms"]) for r in records)
    size = meta["weight_file_bytes"]
    bf = mode == "bf16"
    error = 0. if bf else read(a.out/"probe.json")["percent"][mode]
    report = dict(mode=mode, questions=n, complete=n == a.limit,
                  file_GiB=size/2**30, compression_ratio=1. if bf else meta["compression_ratio"],
                  file_bpw=meta["file_bpw"], **peaks,
                  weight_mse=0. if bf else meta["weight_mse"],
                  weight_nmse=0. if bf else meta["weight_nmse"],
                  matrix_relative_error_pct=error, probe_questions=a.probe,
                  correct=sum(hits.values()), micro_pct=100*sum(hits.values())/n,
                  macro_pct=statistics.mean(s["accuracy_pct"] for s in subjects),
                  conversion_s=0. if bf else meta["conversion_seconds"],
                  **setup, forward_s=sum(fw)/1000, mean_forward_ms=statistics.mean(fw),
                  p50_forward_ms=statistics.median(fw), p95_forward_ms=fw[math.ceil(.95*n)-1],
                  end_to_end_s=e2e/1000, mean_end_to_end_ms=e2e/n, questions_per_s=1000*n/e2e,
                  input_tokens_per_forward_s=sum(int(r["tokens"]) for r in records)*1000/sum(fw))
    ops.write_json(a.out/mode/"summary.json", report)
    print(f"{mode} {n}/{a.limit} 题，准确率 {report['micro_pct']:.3f}%，"
          f"平均前向 {report['mean_forward_ms']:.2f} ms，端到端 {e2e/n:.2f} ms/题", flush=True)


def previous(path, questions):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"结果文件表头不匹配：{path}")
        rows = list(reader)
    for i, r in enumerate(rows):
        s, idx, q = questions[i]
        if ((s, str(idx), q["Answer"]) != (r["subject"], r["row"], r["answer"])
                or int(r["correct"]) != (r["answer"] == r["prediction"])
                or not r["end_to_end_ms"]):
            raise ValueError(f"{path} 第 {i+1} 项异常，请检查或换 --tag。")
    return rows


def evaluate(a, tok, questions):
    import psutil
    mode = a.worker
    folder = a.out/mode
    folder.mkdir(exist_ok=True)
    path = folder/"predictions.csv"
    summary = folder/"summary.json"
    old = read(summary) if summary.exists() else {}
    records = previous(path, questions)
    if old.get("complete") and len(records) == a.limit:
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if mode == "bf16":
        from transformers import AutoModelForCausalLM
        meta, _ = base.storage()
        model = AutoModelForCausalLM.from_pretrained(
            base.MODEL, dtype=torch.bfloat16, use_kernels=False, local_files_only=True,
            device_map="auto", max_memory={0: f"{a.gpu_gib}GiB", "cpu": "8GiB"}).eval()
    else:
        meta = ops.manifest(a.weights)
        model = ops.load_quant(a.weights, mode)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    choices = [tok.encode(k, add_special_tokens=False) for k in base.LABELS]
    if any(len(c) != 1 for c in choices) or len(set(c[0] for c in choices)) != 4:
        raise RuntimeError("分词器不满足 A/B/C/D 单 token 约束。")
    ids = [c[0] for c in choices]
    for k in range(a.warmup):
        forward(model, tokenize(tok, questions[k % len(questions)][2]))
    torch.cuda.synchronize()
    setup = dict(last_load_s=loaded-start, last_warmup_s=time.perf_counter()-loaded)
    process = psutil.Process()
    def checkpoint():
        torch.cuda.synchronize()
        peaks = dict(cpu_peak_wset_MiB=process.memory_info().peak_wset,
                     cuda_peak_alloc_MiB=torch.cuda.max_memory_allocated(),
                     cuda_peak_reserved_MiB=torch.cuda.max_memory_reserved())
        peaks = {k: max(old.get(k, 0.), v/2**20) for k,v in peaks.items()}
        summarize(a, mode, records, meta, peaks, setup)

    try:
        with path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if not f.tell():
                writer.writeheader()
                f.flush()
            for subject, row, q in questions[len(records):]:
                start = time.perf_counter()
                inputs = tokenize(tok, q)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = forward(model, inputs)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                scores = logits[0,-1,ids].float().cpu()
                del logits
                if not torch.isfinite(scores).all():
                    raise ValueError(f"{subject} #{row} 出现非有限值")
                pred = base.LABELS[scores.argmax().item()]
                probs = scores.softmax(0).tolist()
                end = time.perf_counter()
                record = dict(subject=subject, row=row, answer=q["Answer"], prediction=pred,
                              correct=int(pred == q["Answer"]), tokens=inputs.input_ids.shape[1],
                              forward_ms=1000*(t1-t0), end_to_end_ms=1000*(end-start))
                record.update(zip(base.FIELDS[-4:], probs))
                writer.writerow(record)
                f.flush()
                records.append(record)
                if len(records) <= 3 or len(records) % 25 == 0:
                    print(f"{mode} [{len(records)}/{a.limit}] {subject} #{row} "
                          f"{record['forward_ms']:.1f} ms", flush=True)
                if len(records) % 100 == 0 and len(records) != a.limit:
                    checkpoint()
    finally:
        checkpoint()


def worker(a):
    global torch, ops
    import torch
    import int4_ops as ops
    if not torch.cuda.is_available():
        sys.exit("请在 qwen_env 的 CUDA 环境下运行。")
    torch.manual_seed(base.SEED)
    with torch.inference_mode():
        if a.worker == "prepare":
            ops.self_check()
            ops.prepare(a.weights)
            return
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True)
        questions = base.read_questions()[0][:a.limit]
        if a.worker == "probe":
            probe(a, tok, questions)
        else:
            evaluate(a, tok, questions)


def compare(a, cfg):
    results = [read(a.out/m/"summary.json") for m in ALL if (a.out/m/"summary.json").exists()]
    results = [r for r in results if r["complete"] and r["questions"] == a.limit]
    if not results:
        return
    refs = {r["mode"]: r for r in results}
    bf = refs.get("bf16")
    origin = "本次计时 BF16"
    if not bf:
        # 复用原始基准的相同前缀；绝不以全量准确率减去子集准确率。
        folder = HERE/"baseline_results"/"full"
        if (folder/"run.json").exists():
            prev = read(folder/"run.json")
            if (prev["dataset_sha256"] == cfg["data"] and prev["seed"] == base.SEED
                    and prev["weights"] == cfg["weights"] and prev["script_sha256"] == cfg["scripts"]["qwen_baseline.py"]):
                qs = base.read_questions()[0]
                rows = base.resume(folder/"predictions.csv", qs)[:a.limit]
                if len(rows) == a.limit:
                    bf = dict(micro_pct=100*sum(int(x["correct"]) for x in rows)/len(rows))
                    origin = "原基准相同题目"
    if not bf:
        raise RuntimeError("缺少同题基准，请加入 --modes bf16 或恢复原始基准目录。")
    for r in results:
        loss = bf["micro_pct"] - r["micro_pct"]
        r.update(reference=origin, baseline_pct=bf["micro_pct"], accuracy_drop_pp=loss,
                 relative_loss_pct=100*loss/bf["micro_pct"] if bf["micro_pct"] else None,
                 speedup_vs_bf16=bf["mean_forward_ms"]/r["mean_forward_ms"] if "mean_forward_ms" in bf else None)
        match = refs.get("dq"+r["mode"][-1]) if r["mode"].startswith("int") else None
        r["speedup_vs_matched_dq"] = match["mean_forward_ms"]/r["mean_forward_ms"] if match else None
    with (a.out/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print("对比表：", a.out/"comparison.csv", flush=True)


def launch(a):
    from importlib.metadata import version
    def run(job):
        print(f"启动 {job} …", flush=True)
        subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                        *sys.argv[1:], "--worker", job], check=True)
    a.out.mkdir(exist_ok=True, parents=True)
    scripts = {n: hashlib.sha256((HERE/n).read_bytes()).hexdigest()
               for n in ["qwen_baseline.py", "qwen_int4.py", "int4_ops.py"]}
    files = {p.name:[p.stat().st_size, p.stat().st_mtime_ns]
             for p in sorted(base.MODEL.glob("model-*.safetensors"))}
    cfg = dict(total=a.limit, seed=base.SEED, data=base.read_questions()[1], weights=files,
               scripts=scripts, probe=a.probe, warmup=a.warmup, gpu_gib=a.gpu_gib,
               torch=version("torch"), transformers=version("transformers"))
    config = a.out/"run.json"
    if config.exists():
        if read(config) != cfg:
            sys.exit("实验配置已变化，请使用新的 --tag。")
    else:
        config.write_text(json.dumps(cfg, indent=2), "utf-8")
    if any(m != "bf16" for m in a.modes):
        if not (a.out/"probe.json").exists():
            run("prepare")
            run("probe")
    for mode in dict.fromkeys(a.modes):
        path = a.out/mode/"summary.json"
        if path.exists() and read(path)["complete"] and (a.out/mode/"predictions.csv").exists():
            print(f"{mode} 已完成，保留原测量值。")
        else:
            run(mode)
    compare(a, cfg)


if __name__ == "__main__":
    args = arguments()
    try:
        if args.worker:
            worker(args)
        else:
            launch(args)
    except KeyboardInterrupt:
        sys.exit("已中断，重复同一命令续测。")
