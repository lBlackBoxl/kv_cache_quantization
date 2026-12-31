"""Qwen3-4B 原始 BF16 基准。用 qwen_env 运行；--limit 5 试跑，省略则全量。

每题一次前向，按 A/B/C/D 的条件概率选答案。结果保存在脚本旁的
baseline_results 下。重复执行同一命令会续测；独立复测请指定新的 --output。
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"

HERE = Path(__file__).resolve().parent
ROOT = Path(r"C:\Cheng_Memory\Database\毕业设计\modle")
MODEL = ROOT / "Qwen3-4B-Instruct-2507"
DATA = ROOT / "CMMLU-test"
LABELS = "ABCD"
SEED = 42
GIB = 2**30
FIELDS = ["subject", "row", "answer", "prediction", "correct", "tokens",
          "p_A", "p_B", "p_C", "p_D"]


def read_questions():
    """row 为去掉表头后的记录序号，从 1 开始。"""
    digest = hashlib.sha256()
    rows = []
    paths = sorted(DATA.glob("*.csv"))
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        with path.open(encoding="utf-8-sig", newline="") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                if r["Answer"] not in tuple(LABELS) or not all(
                        r[k].strip() for k in ("Question", *LABELS)):
                    raise ValueError(f"数据异常：{path.name} 第 {i} 题")
                rows.append((path.stem, i, r))
    if len(paths) != 67 or len(rows) != 11582:
        raise ValueError(f"请检查 {DATA}，发现 {len(paths)} 科、{len(rows)} 题。")
    random.Random(SEED).shuffle(rows)
    return rows, digest.hexdigest()


def prompt(row):
    options = "\n".join(f"{k}. {row[k]}" for k in LABELS)
    return ("请回答下面的单项选择题。只输出正确选项的大写字母（A、B、C 或 D）。"
            f"\n{row['Question']}\n{options}\n答案：")


def storage():
    """以权重分片文件的逻辑字节数为准，另报不含文件头的张量净大小。"""
    from safetensors import safe_open
    index = json.loads((MODEL / "model.safetensors.index.json").read_text("utf-8"))
    weight_map = index["weight_map"]
    size = params = count = 0
    files = {}
    for name in sorted(set(weight_map.values())):
        path = MODEL / name
        stat = path.stat()
        files[name] = [stat.st_size, stat.st_mtime_ns]
        size += stat.st_size
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_slice(key)
                if weight_map.get(key) != name or tensor.get_dtype() != "BF16":
                    raise ValueError(f"权重索引或精度异常：{key}")
                params += math.prod(tensor.get_shape())
                count += 1
    if count != len(weight_map) or params != 4022468096:
        raise ValueError("模型权重不完整或不是预期的 Qwen3-4B。")
    return dict(parameters=params, weight_file_bytes=size, weight_file_GiB=size/GIB,
                tensor_bytes=params*2, file_bpw=8*size/params, tensor_bpw=16), files


def resume(path, questions):
    records = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError("续测文件表头不匹配，请检查结果文件。")
            for i, r in enumerate(reader):
                subject, row, q = questions[i]
                if ((r["subject"], r["row"], r["answer"]) != (subject, str(row), q["Answer"])
                        or r["prediction"] not in tuple(LABELS) or not r["p_D"]
                        or int(r["correct"]) != int(r["prediction"] == r["answer"])):
                    raise ValueError(f"续测记录第 {i+1} 行异常，请检查 {path}。")
                records.append(r)
    return records


def report(out, records, total, sizes, memory):
    counts = Counter(r["subject"] for r in records)
    hits = Counter(r["subject"] for r in records if int(r["correct"]))
    n = len(records)
    correct = sum(hits.values())
    micro = 100*correct/n if n else None
    macro = (100*sum(hits[s]/counts[s] for s in counts)/len(counts) if n else None)
    with (out/"subjects.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "questions", "correct", "accuracy_pct"])
        for s in sorted(counts):
            w.writerow([s, counts[s], hits[s], 100*hits[s]/counts[s]])
    result = {
        "model": MODEL.name, "dtype": "BF16", "storage": sizes,
        "peak_memory_MiB": memory,
        "memory_note": "含加载和推理，跨续测取各项最大值。Windows 进程工作集和 PyTorch 显存分开记录。",
        "cmmlu": dict(target=total, evaluated=n, correct=correct, subjects=len(counts),
                      complete=n == total, full_test=n == 11582,
                      micro_accuracy_pct=micro, macro_accuracy_pct=macro),
        "reference_only": {
            "note": "原模型自身对照的定义值，非量化实测。精度损失以总体准确率为准。",
            "compression_ratio": 1.0, "weight_mse": 0.0, "weight_nmse": 0.0,
            "matrix_relative_error_pct": 0.0,
            "relative_accuracy_loss_pct": 0.0 if correct else None,
            "accuracy_drop_pp": 0.0 if n else None
        }
    }
    tmp = out/"summary.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out/"summary.json")
    if n:
        print(f"已测 {n}/{total} 题，答对 {correct} 题，整体 {micro:.3f}%，"
              f"已测学科平均 {macro:.3f}%")
    print("峰值内存 (MiB)：", memory)
    print("结果目录：", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="固定随机顺序取前 N 题，默认全量")
    parser.add_argument("--output", type=Path, help="可选的独立结果目录")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 11582:
        parser.error("--limit 应在 1 到 11582 之间")
    import psutil
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        sys.exit(f"当前解释器 {sys.executable} 未检测到 CUDA。请使用 {ROOT / 'qwen_env/Scripts/python.exe'}")

    questions, data_hash = read_questions()
    questions = questions[:args.limit]
    total = len(questions)
    out = (args.output or HERE/"baseline_results"/(
        "full" if total == 11582 else f"sample_{total}")).resolve()
    sizes, files = storage()
    print(f"模型 {sizes['weight_file_GiB']:.5f} GiB，文件 BPW {sizes['file_bpw']:.6f}")
    print(f"设备：{torch.cuda.get_device_name(0)}，测试题量 {total}，输出到 {out}")
    config = dict(dataset_sha256=data_hash, seed=SEED, total=total, weights=files,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  prompt_example=prompt(questions[0][2]), batch_size=1,
                  scoring="zero-shot，首个回答位置的 A/B/C/D logits 四选一归一化")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out/"run.json"
    predictions = out/"predictions.csv"
    if manifest.exists():
        if json.loads(manifest.read_text("utf-8")) != config:
            sys.exit("测试配置已改变，请用 --output 指定新目录，避免混合结果。")
    elif any(out.iterdir()):
        sys.exit("输出目录非空且缺少 run.json，请选择新目录。")
    else:
        manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    records = resume(predictions, questions)
    summary = out/"summary.json"
    memory = json.loads(summary.read_text("utf-8"))["peak_memory_MiB"] if summary.exists() else {}
    if len(records) == total:
        print("本组已完成，直接读取已有结果。")
        report(out, records, total, sizes, memory)
        return
    print(f"从第 {len(records)+1} 题开始，加载本地模型……", flush=True)
    torch.cuda.reset_peak_memory_stats(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    choices = [tokenizer.encode(k, add_special_tokens=False) for k in LABELS]
    if any(len(c) != 1 for c in choices) or len(set(c[0] for c in choices)) != 4:
        raise ValueError("当前分词器不支持单 token 字母评分。")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, use_kernels=False, local_files_only=True,
        device_map="auto", max_memory={0: "5GiB", "cpu": "8GiB"}
    ).eval()
    device = model.get_input_embeddings().weight.device
    ids = [c[0] for c in choices]
    process = psutil.Process()

    def checkpoint():
        torch.cuda.synchronize(0)
        peaks = dict(cpu_process_peak_wset=process.memory_info().peak_wset,
                     cuda_allocated=torch.cuda.max_memory_allocated(0),
                     cuda_reserved=torch.cuda.max_memory_reserved(0))
        for k, value in peaks.items():
            memory[k] = max(memory.get(k, 0), value/2**20)
        report(out, records, total, sizes, memory)

    try:
        with predictions.open("a", encoding="utf-8-sig", newline="") as f, torch.inference_mode():
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if f.tell() == 0:
                writer.writeheader()
                f.flush()
            for subject, row, q in questions[len(records):]:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt(q)}],
                    tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
                # 只保留最后位置的词表输出，不生成长文本，不存 KV Cache。
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
                scores = logits[0, -1, ids].float().cpu()
                del logits
                if not torch.isfinite(scores).all():
                    raise ValueError(f"{subject} 第 {row} 题出现非有限分数。")
                pred = LABELS[scores.argmax().item()]
                rec = dict(subject=subject, row=row, answer=q["Answer"], prediction=pred,
                           correct=int(pred == q["Answer"]), tokens=inputs.input_ids.shape[1])
                rec.update(zip(FIELDS[-4:], scores.softmax(dim=0).tolist()))
                writer.writerow(rec)
                f.flush()
                records.append(rec)
                n = len(records)
                if n <= 5 or n % 10 == 0:
                    print(f"[{n}/{total}] {subject} #{row} 预测 {pred}，答案 {q['Answer']}", flush=True)
                if n % 100 == 0 and n < total:
                    checkpoint()
    except KeyboardInterrupt:
        print("\n已停止，重新执行相同命令即可继续。")
    finally:
        checkpoint()


if __name__ == "__main__":
    main()
