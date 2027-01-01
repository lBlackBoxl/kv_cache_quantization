"""CMMLU: score the last prompt position by actually reading the compressed cache."""
import os
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("QWEN_KV_PROJECT", HERE))
sys.path.insert(0, str(PROJECT))
import qwen_baseline as base
import int4_ops as ops
import torch
from kv_methods import Config, LayerCache, PromptCache

BRANCHES = ("int4_cache", "kivi", "ott0", "ott")
ALL = ("bf16", "dq4", "int4", *BRANCHES)
ORIG = PROJECT/"baseline_results"/"full"
OLD = PROJECT/"int4_work"/"full4_11582"
WEIGHTS = PROJECT/"int4_work"/"w4"


def read(p):
    return json.loads(p.read_text("utf-8"))


def data():
    qs, fingerprint = base.read_questions()
    specs = [read(ORIG/"run.json"), read(OLD/"run.json")]
    if any(s.get("data", s.get("dataset_sha256")) != fingerprint or
           s["seed"] != base.SEED or s["weights"] != ops.manifest(WEIGHTS)["source"] for s in specs):
        raise ValueError("已有基准与本次数据、题序或模型不一致。")
    history = {}
    for m, folder in (("bf16", ORIG), ("dq4", OLD/"dq4"), ("int4", OLD/"int4")):
        f = folder/"predictions.csv"
        with f.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(qs):
            raise ValueError(f"历史测试未完成：{f}")
        for i, (s, j, q) in enumerate(qs):
            r = rows[i]
            if ((r["subject"], r["row"], r["answer"]) != (s, str(j), q["Answer"])
                    or int(r["correct"]) != int(r["prediction"] == q["Answer"])):
                raise ValueError(f"历史题目不匹配：{f} #{i+1}")
        history[m] = rows
    return qs, history, fingerprint


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True)
    labels = [tok.encode(k, add_special_tokens=False) for k in base.LABELS]
    if len(set(x[0] for x in labels)) != 4 or any(len(x) != 1 for x in labels):
        raise ValueError("需要四个单 token 标签。")
    return tok, [x[0] for x in labels]


def encode(tok, q):
    text = tok.apply_chat_template([dict(role="user", content=base.prompt(q))],
                                   tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def call(model, x, cache, start=0, prefill=False):
    # Equal prompt lengths inside a batch, no padding. SDPA is causal in prefill.
    pos = torch.arange(start, start+x.shape[1], device=x.device)[None, :]
    args = dict(input_ids=x, cache=cache, use_cache=True,
                attention_mask={"full_attention": None}, position_ids=pos)
    if prefill:
        model.model(**args)
        return
    return model(**args, logits_to_keep=1).logits[:, -1]


class Shared:
    """Share exact INT4 projection prefill, then fork independent last-token histories.
    For accuracy only: compressed states are built one layer at a time. Do not
    attribute the wall time or the peak of this shared pass to separate branches.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.raw = {}
        self.sizes = dict.fromkeys(BRANCHES, 0)
        self.metrics = defaultdict(list)
        self.length = 0

    def get_seq_length(self, *args):
        return self.length

    def update(self, k, v, layer_idx, **kwargs):
        if layer_idx not in self.raw:
            self.raw[layer_idx] = (k, v)
            self.length = k.shape[2]
            return k, v
        pk, pv = self.raw[layer_idx]
        outs = []
        for mode, kc, vc in zip(BRANCHES, k.chunk(len(BRANCHES)), v.chunk(len(BRANCHES))):
            state = LayerCache(mode, layer_idx, self.cfg)
            # At final attention read all complete groups are eligible, including
            # any boundary crossed by the last token. No future token is visible.
            key, val = torch.cat((pk,kc),2), torch.cat((pv,vc),2)
            state.append(key, val)
            self.sizes[mode] += state.nbytes() // len(pk)
            kh, vh = state.read()
            outs.append((kh,vh))
            if mode in ("kivi", "ott", "ott0"):
                def energy(a):
                    return a.float().square_().sum((1,2,3))
                self.metrics[mode].append(torch.stack((
                    energy(kh.float()-key), energy(key), energy(vh.float()-val), energy(val)), -1))
        return tuple(torch.cat(z,0) for z in zip(*outs))


def parallel(model, ids, labels, cfg):
    cache = Shared(cfg)
    call(model, ids[:,:-1], cache, prefill=True)
    result = call(model, ids[:,-1:].repeat(len(BRANCHES), 1), cache, ids.shape[1]-1)[:,labels]
    if len(cache.raw) != 36 or not all(cache.sizes.values()) or not result.isfinite().all():
        raise RuntimeError("缓存未正确参与每层解码，或分数无效。")
    probs = result.float().softmax(-1).reshape(len(BRANCHES),len(ids),4).cpu().tolist()
    stats = {m: torch.stack(x).sum(0).cpu().tolist() for m,x in cache.metrics.items()}
    return probs, cache.sizes, stats


def single(model, ids, labels, cfg, mode):
    cache = PromptCache(mode, cfg)
    call(model, ids[:,:-1], cache, prefill=True)
    scores = call(model, ids[:,-1:], cache, ids.shape[1]-1)[:,labels]
    return scores.float().softmax(-1), cache


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--bits", type=int, default=2, choices=(2,4))
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--kivi-r", type=int, default=32)
    p.add_argument("--ott-r", type=int, default=32)
    p.add_argument("--pool", type=int, default=3)
    p.add_argument("--tokens", type=int, default=4096, help="每批次最高 token 数预算")
    p.add_argument("--output", type=Path)
    p.add_argument("--check", action="store_true", help="对比独立缓存与共享前缀的推理结果")
    a = p.parse_args()
    a.limit = 11582 if a.full else a.limit
    if not 1 <= a.limit <= 11582 or a.tokens < 1:
        p.error("无效的 limit 或 tokens")
    a.cfg = Config(a.bits,a.group,a.kivi_r,a.ott_r,a.pool)
    a.out = (a.output or HERE/"kv_results"/f"kv{a.bits}_g{a.group}_{a.limit}").resolve()
    return a


def save_batch(path, rows):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False), "utf-8")
    os.replace(temp, path)


def done_rows(folder):
    rows = {}
    for file in sorted((folder/"batches").glob("*.json")):
        for x in read(file):
            if x["i"] in rows:
                raise RuntimeError(f"重复题目：{file}")
            rows[x["i"]] = x
    return rows


@torch.inference_mode()
def main(a):
    qs, hist, fingerprint = data()
    batches = a.out/"batches"
    batches.mkdir(parents=True, exist_ok=True)
    cfg = dict(kv=asdict(a.cfg), total=a.limit, dataset=fingerprint, seed=base.SEED,
               backend=str(torch.__version__), model=ops.manifest(WEIGHTS)["source"],
               code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                     (HERE/"kv_methods.py", HERE/"kv_cmmlu.py", PROJECT/"int4_ops.py", PROJECT/"qwen_baseline.py")})
    conf = a.out/"config.json"
    if conf.exists() and read(conf) != cfg:
        raise ValueError("实验配置改变，请使用不同的 --output 路径。")
    ops.write_json(conf,cfg)
    done = done_rows(a.out)
    pending = defaultdict(list)
    for i in range(a.limit):
        if i not in done:
            pending[int(hist["bf16"][i]["tokens"])].append(i)
    if pending:
        tok, labels = tokenizer()
        ops.self_check()
        model = ops.load_quant(WEIGHTS, "int4")
        groups = []
        for length, indices in sorted(pending.items(),key=lambda z:-len(z[1])):
            n = max(1, a.tokens//length)
            groups.extend((length, indices[j:j+n]) for j in range(0,len(indices),n))
        start = time.perf_counter()
        processed = len(done)
        for batchno,(length,indices) in enumerate(groups,1):
            rows = [encode(tok,qs[i][2]) for i in indices]
            if not all(len(row)==length for row in rows):
                raise ValueError("与基准 Token 数不符。")
            ids = torch.tensor(rows, device="cuda")
            probs, sizes, stats = parallel(model, ids, labels, a.cfg)
            if a.check and batchno == 1:
                for branch, prob in zip(BRANCHES,probs):
                    y, cache = single(model,ids,labels,a.cfg,branch)
                    diff = (y.cpu()-torch.tensor(prob)).abs().max().item()
                    print(branch, "并行与单独执行最大概率差", diff, "KV bytes",cache.nbytes(), flush=True)
                    if diff > .001:
                        raise ValueError("共享前缀核对失败。请使用相同的矩阵批尺寸复核。")
            saved = []
            for j,i in enumerate(indices):
                saved.append(dict(i=i,tokens=length,sizes=sizes,
                                  probs={m:p[j] for m,p in zip(BRANCHES,probs)},
                                  errors={m:s[j] for m,s in stats.items()}))
            save_batch(batches/f"{indices[0]:05d}.json",saved)
            processed += len(indices)
            if batchno <= 3 or batchno % 10 == 0 or processed == a.limit:
                print(f"{processed}/{a.limit}, batch {batchno}/{len(groups)}, "
                      f"{time.perf_counter()-start:.1f}s, GPU peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
    print("计算完成，逐批结果：",batches)
    if (HERE/"kv_report.py").exists():
        from kv_report import report
        report(a.out)


if __name__ == "__main__":
    try:
        main(parse())
    except KeyboardInterrupt:
        sys.exit("已保存完整批次，运行相同命令续测。")
