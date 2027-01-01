"""Small deterministic CPU tests. No model loads or GPU use."""
import torch
from kv_methods import Config, Block, LayerCache, Outliers


def check():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Varying token and channel distributions expose transposed dimensions.
    k = torch.randn(2, 3, 96, 128).bfloat16()
    v = torch.randn_like(k)
    k[..., 5] = 3.5
    v[:, :, 7, :] = -2.
    for bits in (2,4):
        cfg = Config(bits=bits)
        for x, is_key in ((k,True),(v,False)):
            compressed = Block(x, is_key, cfg)
            z = compressed.read()
            assert z.shape == x.shape and z.dtype == x.dtype
            assert compressed.p.numel()*8 == x.numel()*bits
            for i in (0,1,2):
                q = x[:,:,(i*32):((i+1)*32),:] if is_key else x[:,:,:,i*32:(i+1)*32]
                ref = z[:,:,(i*32):((i+1)*32),:] if is_key else z[:,:,:,i*32:(i+1)*32]
                dim = 2 if is_key else 3
                lo = q.float().amin(dim, keepdim=True)
                hi = q.float().amax(dim, keepdim=True)
                m = (1<<bits)-1
                step = ((hi-lo)/m).half().float()
                codes = ((q.float()-lo)/step.masked_fill(step==0,1)).round().clamp(0,m)
                assert torch.equal(ref, (codes*step+lo).bfloat16())
        for mode in ("int4_cache","kivi","ott0","ott"):
            cache = LayerCache(mode,2,cfg)
            cache.append(k[:,:,:31],v[:,:,:31])
            for t in range(32,97):
                cache.append(k[:,:,t-1:t],v[:,:,t-1:t])
                if t in (32,33,63,64,65,95,96):
                    one = LayerCache(mode,2,cfg)
                    one.append(k[:,:,:t],v[:,:,:t])
                    for x,y in zip(cache.read(),one.read()):
                        assert torch.equal(x,y), (bits,mode,t)
                    if mode=="kivi":
                        assert cache.kr.size(2)==t%32 and cache.vr.size(2)==32
                    if mode=="ott":
                        assert cache.kr.size(2)==32+(t%32)
    # Non-grid values: keep the smallest L1 vectors, not the largest.
    # A later block displaces all initial outliers, overflow capacity only two.
    cfg = Config(overflow=2)
    k = torch.ones(1,1,128,128,dtype=torch.bfloat16)*8
    k[:,:,2:5] = torch.tensor([.14,.22,.34]).view(1,1,3,1)
    k[:,:,35:38] = torch.tensor([.015,.02,.03]).view(1,1,3,1)
    k[:,:,65:68] = .001
    v = torch.randn_like(k)
    cache = LayerCache("ott",2,cfg)
    cache.append(k,v)
    o = cache.outliers
    assert o.used.item() == 5
    pos = [int(p) for idx, mask, _,_ in o.saved for p in idx[mask]]
    assert sorted(pos)==[2,3,4,35,36]
    for z,x in zip(cache.read(),(k,v)):
        assert torch.equal(z[:,:,pos], x[:,:,pos]) and z.shape==x.shape
    assert LayerCache("ott",0,cfg).outliers is None and LayerCache("ott",1,cfg).outliers is None
    print("OK: KV2/KV4 packing, axes, constant groups, streaming, eviction, restoration, pool limit.")


if __name__ == "__main__":
    check()
