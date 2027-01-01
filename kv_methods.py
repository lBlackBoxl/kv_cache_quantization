"""Asymmetric KIVI and OTT cache for Qwen3, B x KV head x token x channel.
Keep the causal prefill exact. Restore the packed history only at attention reads.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Config:
    bits: int = 2
    group: int = 32
    kivi_r: int = 32
    ott_r: int = 32
    pool: int = 3
    overflow: int = 32
    skip: int = 2

    def __post_init__(self):
        if (self.bits not in (2, 4) or self.group not in (16, 32, 64, 128)
                or self.kivi_r < self.group or self.kivi_r % self.group
                or self.ott_r < 0 or not 0 < self.pool < self.group
                or self.overflow < 0 or self.skip < 0):
            raise ValueError("请检查 KV 位宽、分组和窗口设置。")


class Block:
    """K: group across time, V: group across feature dim; real 2/4-bit packing."""
    def __init__(self, x, is_key, cfg):
        self.is_key, self.bits, self.shape = is_key, cfg.bits, x.shape
        if is_key:
            x = x.transpose(-1, -2)
        self.layout = x.shape
        v = x.float().unflatten(-1, (-1, cfg.group))
        lo, hi = torch.aminmax(v, dim=-1, keepdim=True)
        levels = (1 << cfg.bits)-1
        self.lo = lo.to(torch.bfloat16)
        self.scale = ((hi-lo) / levels).half()
        s = self.scale.float()
        q = ((v-lo) / torch.where(s == 0, 1., s)).round_().clamp_(0, levels).byte()
        p = q[..., 0::2] | (q[..., 1::2] << cfg.bits)
        if cfg.bits == 2:
            p = p[..., 0::2] | (p[..., 1::2] << 4)
        self.p = p.contiguous()

    def read(self):
        halves = torch.stack((self.p & 15, self.p >> 4), -1).flatten(-2)
        if self.bits == 2:
            halves = torch.stack((halves & 3, halves >> 2), -1).flatten(-2)
        v = (halves.float() * self.scale.float() + self.lo.float()).bfloat16().reshape(self.layout)
        return v.transpose(-1, -2) if self.is_key else v

    def nbytes(self):
        return self.p.nbytes + self.scale.nbytes + self.lo.nbytes


class Outliers:
    """OTT §3.2, Appendix E. Each sample and KV head has an independent pool.

    Append-only sidecar holds every winner, including retired winners. Therefore
    eviction needs no rewrite of older codes. Scores alone track the active top N.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.best = self.used = None
        self.saved = []
        self.offset = 0

    def trace(self, k, v):
        g, n = self.cfg.group, self.cfg.pool
        cap = n+self.cfg.overflow
        scores = k.float().abs().sum(-1)
        if self.best is None:
            self.best = scores.new_full((*scores.shape[:2], n), float("inf"))
            self.used = torch.zeros_like(scores[..., :1], dtype=torch.int32)
        keep = []
        for block in scores.split(g, dim=2):
            merged = torch.cat((self.best, block), -1)
            order = merged.argsort(dim=-1, stable=True)[..., :n]
            enters = order >= n
            accepted = enters & (enters.int().cumsum(-1) + self.used <= cap)
            self.used = self.used + accepted.sum(-1, keepdim=True, dtype=torch.int32)
            # Once capacity is exhausted, further candidates are ignored.
            self.best = merged.gather(-1, order)
            m = torch.zeros_like(merged, dtype=torch.bool)
            m.scatter_(-1, order, accepted)
            keep.append(m[..., n:])
        mask = torch.cat(keep, -1)
        # Rectangular buffers avoid a CUDA synchronization per head. Count padding too.
        slots = min(cap, n*len(keep))
        valid, pos = mask.byte().topk(slots, dim=2)
        idx = pos.unsqueeze(-1).expand(-1, -1, -1, k.size(-1))
        self.saved.append(((pos+self.offset).int(), valid.bool(),
                           k.gather(2, idx), v.gather(2, idx)))
        self.offset += k.size(2)

        def fill(z):
            groups = z.unflatten(2, (-1, g))
            avg = groups.float().mean(3, keepdim=True).to(z.dtype)
            return torch.where(mask.unflatten(2, (-1, g)).unsqueeze(-1),
                               avg, groups).flatten(2, 3)
        return fill(k), fill(v)

    def restore(self, k, v):
        # Restore once at the original position; do not attend to the mean twice.
        for pos, valid, k0, v0 in self.saved:
            idx = pos.long().unsqueeze(-1).expand_as(k0)
            for z, original in ((k,k0), (v,v0)):
                z.scatter_(2, idx, torch.where(valid.unsqueeze(-1), original, z.gather(2, idx)))

    def nbytes(self):
        if self.best is None:
            return 0
        return self.best.nbytes + self.used.nbytes + sum(t.nbytes for batch in self.saved for t in batch)


class LayerCache:
    """One layer, supports arbitrary prefill and one-token decode steps."""
    def __init__(self, mode, layer, cfg):
        self.cfg, self.mode = cfg, mode
        self.keys, self.values = [], []
        self.kr = self.vr = None
        self.outliers = Outliers(cfg) if mode == "ott" and layer >= cfg.skip else None

    def append(self, k, v):
        if self.kr is not None:
            k = torch.cat((self.kr, k), 2)
            v = torch.cat((self.vr, v), 2)
        c = self.cfg
        if self.mode == "kivi":
            # KIVI Algorithm 1: K flushed every R, V slides token by token.
            nk = k.size(2) // c.kivi_r * c.kivi_r
            nv = max(0, v.size(2)-c.kivi_r)
        elif self.mode in ("ott", "ott0"):
            # OTT: keep R most recent tokens plus any incomplete group.
            nk = nv = max(0, k.size(2)-c.ott_r) // c.group * c.group
        else:
            self.kr, self.vr = k, v
            return
        kg, vg = k[:, :, :nk], v[:, :, :nv]
        if self.outliers is not None and nk:
            kg, vg = self.outliers.trace(kg, vg)
        if nk:
            self.keys.append(Block(kg, True, c))
        if nv:
            self.values.append(Block(vg, False, c))
        # A view would pin the entire original K/V storage.
        self.kr = k[:, :, nk:].clone() if nk else k
        self.vr = v[:, :, nv:].clone() if nv else v

    def read(self):
        k = torch.cat([b.read() for b in self.keys]+[self.kr], 2) if self.keys else self.kr
        v = torch.cat([b.read() for b in self.values]+[self.vr], 2) if self.values else self.vr
        if self.outliers is not None:
            self.outliers.restore(k, v)
        return k, v

    def nbytes(self):
        return (sum(b.nbytes() for b in self.keys+self.values) + self.kr.nbytes + self.vr.nbytes
                + (self.outliers.nbytes() if self.outliers is not None else 0))


class PromptCache:
    """Transformers 5.27 Qwen3 attention calls update after RoPE, before grouped query attention."""
    def __init__(self, mode, cfg):
        self.mode, self.cfg = mode, cfg
        self.layers = {}
        self.length = 0

    def get_seq_length(self, *args, **kwargs):
        return self.length

    def update(self, k, v, layer_idx, **kwargs):
        if layer_idx == 0:
            self.length += k.size(2)
        first = layer_idx not in self.layers
        if first:
            self.layers[layer_idx] = LayerCache(self.mode, layer_idx, self.cfg)
        cache = self.layers[layer_idx]
        cache.append(k, v)
        return (k, v) if first else cache.read()

    def nbytes(self):
        return sum(x.nbytes() for x in self.layers.values())
