"""Qwen3-4B 的对称 INT4 PTQ 与两种矩阵计算路径。只使用现有 qwen_env。"""
import csv
import json
import math
import os
import time
from pathlib import Path

import qwen_baseline as base  # 在导入 transformers 前设置离线运行
import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
MODES = ("w4a16", "dq4", "int4", "dq8", "int8")
FORMAT = "Qwen3-4B-W4-channel-fp16-offset8-lowfirst-v1"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def symmetric(x, bits, scale_dtype):
    """末维一组。权重每输出通道一个 S，激活每个 token 一个 S，Z=0。"""
    x = x.float()
    limit = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(-1, keepdim=True) / limit).to(scale_dtype)
    # 包含全零行时避免 0/0。量化使用与保存时相同的 scale。
    scale = torch.where(scale == 0, 1., scale)
    return (x / scale.float()).round_().clamp_(-limit, limit).to(torch.int8), scale


def pack(q):
    if q.shape[-1] % 2:
        raise ValueError("INT4 打包要求输入维度为偶数")
    u = (q + 8).to(torch.uint8)
    return u[:, 0::2] | (u[:, 1::2] << 4)


def unpack(p):
    u = torch.stack((p & 15, p >> 4), dim=-1).flatten(1)
    return u.to(torch.int8).sub_(8)


def integer_dot(a, w):
    """真正的 INT8 x INT8 -> INT32，W4 编码解包成 int8，不做浮点权重还原。"""
    rows = a.size(0)
    # 适配 CUDA GEMM 对大小和对齐的要求。Qwen3 的 K、N 均为 32 的倍数。
    pad = max(32, (rows + 7) // 8 * 8) - rows
    if pad:
        a = F.pad(a, (0, 0, 0, pad))
    return torch._int_mm(a.contiguous(), w.t())[:rows]


class PackedLinear(nn.Module):
    def __init__(self, packed, scale, mode):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.mode = mode
        self.in_features = packed.shape[1] * 2
        self.out_features = packed.shape[0]

    def compute(self, x, mode):
        shape = (*x.shape[:-1], self.out_features)
        a = x.reshape(-1, self.in_features)
        w = unpack(self.packed)
        sw = self.scale.float()
        if mode != "w4a16":
            aq, sx = symmetric(a, int(mode[-1]), torch.float32)
            if mode.startswith("int"):
                # Jacob 等式 (3)-(5)，Sx 为列向量、Sw.T 为行向量。
                # 只缩放输出。与 Qwen 的 BF16 非线性算子连接，不声称全网纯整数。
                acc = integer_dot(aq, w)
                y = acc.float().mul_(sx).mul_(sw.T)
                return y.to(x.dtype).reshape(shape)
            a = (aq.float() * sx).to(x.dtype)
        # 显式反量化路径：仅当前投影临时恢复浮点权重。
        return F.linear(a, (w.float() * sw).to(x.dtype)).reshape(shape)

    def forward(self, x):
        return self.compute(x, self.mode)


def self_check():
    """检查符号、零行、非对齐序列长度、转置和累加精度。显式禁止浮点回退。"""
    if not torch.cuda.is_available() or not hasattr(torch, "_int_mm"):
        raise RuntimeError("需要支持 torch._int_mm 的 CUDA 版 PyTorch，请选用 qwen_env。")
    q = torch.arange(-7, 8, device="cuda", dtype=torch.int8).repeat(2).view(1, -1)
    assert torch.equal(unpack(pack(q)), q)
    gen = torch.Generator(device="cuda").manual_seed(42)
    for n in (1, 69):
        w, sw = symmetric(torch.randn(64, 256, device="cuda", generator=gen), 4, torch.float16)
        x = torch.randn(n, 256, device="cuda", generator=gen).bfloat16()
        x[0].zero_()
        w[0].zero_()
        for bits in (4, 8):
            a, sx = symmetric(x, bits, torch.float32)
            expected = a.cpu().int() @ w.cpu().int().T
            assert torch.equal(integer_dot(a, w).cpu(), expected)
            op = PackedLinear(pack(w), sw, f"int{bits}")
            ref = (expected.cuda().float() * sx * sw.float().T).bfloat16()
            assert torch.equal(op(x), ref)
            fp = (a.float()*sx).bfloat16().float() @ (w.float()*sw.float()).bfloat16().float().T
            torch.testing.assert_close(op.compute(x, f"dq{bits}"), fp.bfloat16(),atol=0.02, rtol=0.01)
    print("自检通过：打包、反量化、CUDA 整数点积与 CPU INT32 参考一致。", flush=True)


def source_map():
    return json.loads((base.MODEL / "model.safetensors.index.json").read_text("utf-8"))["weight_map"]


def original_tensor(index, key, device):
    with safe_open(str(base.MODEL / index[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(device)


def manifest(folder):
    meta = json.loads((folder / "manifest.json").read_text("utf-8"))
    if meta["format"] != FORMAT or meta["source"] != base.storage()[1]:
        raise ValueError("原始权重或量化格式已变化，请使用新的缓存目录。")
    for name, size in meta["files"].items():
        if (folder / name).stat().st_size != size:
            raise ValueError(f"量化文件不完整：{name}")
    return meta


@torch.inference_mode()
def prepare(folder):
    """流式转换，每个 Transformer 块一份文件，保留嵌入、RMSNorm 和权重共享。"""
    if (folder / "manifest.json").exists():
        return manifest(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sizes, source = base.storage()
    index = source_map()
    stats, files = [], {}
    # 一个文件只缓存一个块，避免 16 GB 内存中同时常驻两份模型。
    for i in [*range(36), -1]:
        tensors = {}
        for key in sorted(index):
            if (int(key.split(".")[2]) if key.startswith("model.layers.") else -1) != i:
                continue
            if key.split(".")[-2] not in TARGETS:
                tensors[key] = original_tensor(index, key, "cpu")
                continue
            name = key.removesuffix(".weight")
            w = original_tensor(index, key, "cuda").float()
            q, s = symmetric(w, 4, torch.float16)
            packed = pack(q)
            if not torch.equal(unpack(packed), q) or not torch.isfinite(s).all():
                raise ValueError(f"打包或缩放因子异常：{name}")
            # 仅权重重建误差，不混入激活误差和 BF16 乘法舍入。
            err2 = (w - q.float() * s.float()).square_().sum(dtype=torch.float64).item()
            norm2 = w.square().sum(dtype=torch.float64).item()
            stats.append(dict(layer=name, count=w.numel(), squared_error=err2,squared_norm=norm2, mse=err2/w.numel(), nmse=err2/max(norm2, 1e-30)))
            tensors[name + ".packed"] = packed.cpu()
            tensors[name + ".scale"] = s.cpu()
            del w, q, s, packed
        path = folder / ("shared.safetensors" if i < 0 else f"block_{i:02}.safetensors")
        tmp = path.with_suffix(".partial")
        save_file(tensors, str(tmp))
        os.replace(tmp, path)
        files[path.name] = path.stat().st_size
        del tensors
        if i >= 0 and (i+1) % 6 == 0:
            print(f"已打包 {i+1}/36 个 Transformer 块", flush=True)
    count = sum(r["count"] for r in stats)
    if len(stats) != 252 or count != 3633315840:
        raise ValueError("目标层数量或权重数量不符")
    write_csv(folder/"weight_errors.csv", stats)
    size = sum(files.values())
    err = math.fsum(r["squared_error"] for r in stats)
    meta = dict(format=FORMAT, source=source, files=files, quantized_parameters=count,
                parameters=sizes["parameters"], weight_file_bytes=size,
                compression_ratio=sizes["weight_file_bytes"]/size,
                file_bpw=8*size/sizes["parameters"], weight_mse=err/count,
                weight_nmse=err/math.fsum(r["squared_norm"] for r in stats),
                conversion_seconds=time.perf_counter()-start)
    write_json(folder/"manifest.json", meta)
    print(f"W4 权重文件 {size/2**30:.4f} GiB，转换及校验 {meta['conversion_seconds']:.2f} s")
    return meta


def load_quant(folder, mode):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    meta = manifest(folder)
    cfg = AutoConfig.from_pretrained(base.MODEL, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    replaced = 0
    for filename in meta["files"]:
        with safe_open(str(folder/filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                name, kind = key.rsplit(".", 1)
                if kind == "packed":
                    op = PackedLinear(f.get_tensor(key).cuda(), f.get_tensor(name+".scale").cuda(), mode)
                    orig = model.get_submodule(name)
                    if orig.bias is not None or orig.weight.shape != (op.out_features, op.in_features):
                        raise ValueError(name)
                    model.set_submodule(name, op)
                    replaced += 1
                elif kind == "weight":
                    sub = model.get_submodule(name)
                    sub.weight = nn.Parameter(f.get_tensor(key).cuda(), requires_grad=False)
                elif kind != "scale":
                    raise ValueError(key)
    model.lm_head.weight = model.model.embed_tokens.weight
    if replaced != 252 or any(p.is_meta for p in model.parameters()):
        raise ValueError("量化模型未完整加载")
    return model.cuda().eval()
