"""M4-4. S2 scale selection, uncached integer trajectories and kernel diagnostics."""
from collections import Counter
from contextlib import ExitStack
import math
import statistics

import numpy as np
import torch

from ..paired import check
from . import validation as v


def fp32(value):
    return float(np.float32(value))


class Selector:
    """The layer lookup is shared by both paths. Every forward sets a new call index."""

    def __init__(self, frozen):
        check(frozen["selected"]=="S2" and frozen["zero_point"]==0
              and frozen["integer_bounds"]=={"4":[-8,7],"8":[-128,127]}, "wrong grid")
        self.calls = frozen["calls"]
        self.scales = v.scale_sequence(frozen)
        self.layers = sorted(self.scales[0])
        check(len(self.layers)==55, "missing layers")
        self.unique = {}
        for j,(row,spec,d) in enumerate(zip(self.calls,v.m4_plan.calls(),self.scales,strict=True)):
            check(all(row[k]==spec[k] for k in ("call0","stage","t")), "different scale schedule")
            key = row["stage"],row["scale_group"]
            check(sorted(d)==self.layers and all(set(item)=={4,8} and all(
                  math.isfinite(fp32(x)) and fp32(x)>0 for x in item.values()) for item in d.values()),
                  "invalid scale table")
            check(self.unique.setdefault(key,d)==d, "inconsistent scale group")
        self.j = None
        self.record = None

    def log(self, name, bits, value):
        j = self.j
        row = self.calls[j]
        self.record.append((j,row["stage"],row["t"],name,bits,row["scale_group"],fp32(value)))

    def validate(self, records, bits):
        check(len(records)==6600 and len(bits)==120, "incomplete lookup trace")
        for j,b in enumerate(bits):
            calls = records[j*55:(j+1)*55]
            check(sorted(r[3] for r in calls)==self.layers, "missing or duplicated layer")
            row = self.calls[j]
            for r in calls:
                expected = (j,row["stage"],row["t"],r[3],b,row["scale_group"],fp32(self.scales[j][r[3]][b]))
                check(r==expected, "wrong scale lookup")


class ScaleLookup:
    """IntegerLayer.forward uses self.scales[bits] at the point of quantization."""

    def __init__(self, selector, name):
        self.s = selector
        self.name = name
        self.table = [{b:fp32(x) for b,x in d[name].items()} for d in selector.scales]

    def __getitem__(self, bits):
        value = self.table[self.s.j][bits]
        if self.s.record is not None:
            self.s.log(self.name,bits,value)
        return value


class Fake(v.runner.LoggedInputs):
    def __init__(self, net, selector):
        super().__init__(net)
        self.selector = selector

    def apply_input(self, name, module, args):
        self.selector.log(name,self.mode,self.scales[name][self.mode])
        return super().apply_input(name,module,args)


def install(net, grids, selector):
    from benchmarks import brain_integer as bi
    policy = bi.IntegerPolicy(net,grids,selector.scales[0])
    layers = {n:m for n,m in net.named_modules() if isinstance(m,bi.IntegerLayer)}
    check(sorted(layers)==selector.layers and not any(isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))
          for m in net.modules()), "expected 55 packed layers only")
    for n,m in layers.items():
        m.scales = ScaleLookup(selector,n)
    return policy,layers


def trajectory(net, controller, selector, bits, obs, opts, *, trace=False):
    check(len(bits)==120 and set(bits)<={4,8} and not opts["diagnostics"], "invalid invocation")
    records = [] if trace else None
    selector.record = records
    j = 0

    def denoise(x,t):
        nonlocal j
        if trace:
            check(t.item()==selector.calls[j]["t"], "timestep drift")
        selector.j = j
        controller.mode = bits[j]
        if isinstance(controller,Fake):
            controller.scales = selector.scales[j]
            controller.seen = {}
        y = net(x,t)
        j += 1
        return y

    try:
        result = v.runner.coarse_refine(denoise,*obs,**opts)
    finally:
        selector.j = selector.record = None
    check(j==120, "skipped denoiser call")
    return result, records


def quantize(x,bits,scale):
    from benchmarks import brain_integer as bi
    size = x.numel()
    q = torch.empty((size*bits+7)//8,dtype=torch.uint8 if bits==4 else torch.int8,device=x.device)
    bi._quantize[(bi.triton.cdiv(size,512),)](x.contiguous(),q,1/scale,size,bits,512)
    return q


def product(layer,x,q,bits,scale):
    from benchmarks import brain_integer as bi
    h,w = x.shape[-2:] if layer.conv else (1,1)
    oh = (h+2*layer.pad-layer.kh)//layer.stride+1
    ow = (w+2*layer.pad-layer.kw)//layer.stride+1
    out = x.new_empty((1,layer.n,oh,ow) if layer.conv else (1,layer.n))
    pixels = 64 if oh*ow>=64 else 32
    bi._product[(bi.triton.cdiv(oh*ow,pixels),bi.triton.cdiv(layer.n,32))](
        q,layer.packed,layer.group_scales,layer.bias,out,scale,h,w,oh,ow,layer.k,layer.n,
        layer.kh,layer.kw,layer.stride,layer.pad,bits,32,pixels)
    return out


def code_checks():
    from benchmarks import brain_integer as bi
    from types import SimpleNamespace
    # Odd length, signed ties, nibble order, tail padding and saturation.
    x = torch.tensor([-200.,-128.5,-127.5,-8.5,-7.5,-1.5,-.5,0.,.5,1.5,6.5,7.5,126.5,127.5,200.],
                     device="cuda")
    for bits in (4,8):
        bound = 1<<(bits-1)
        q = quantize(x,bits,1.)
        target = x.round().clamp(-bound,bound-1).to(torch.int8)
        if bits==4:
            t = torch.nn.functional.pad(target,(0,1)).to(torch.uint8)
            target = (t[0::2]&15) | (t[1::2]<<4)
        check(torch.equal(q,target), "signed packing or rounding mismatch")
    layer = torch.nn.Linear(65,3,bias=False).cuda()
    codes = (torch.arange(195).reshape(3,65)%16-8).to(torch.int8)
    layer.weight.copy_(codes.float())
    grid = dict(codes=codes,scales=torch.ones(3,2),group_index=torch.arange(65)//64,
                zero_points=torch.zeros(3,2))
    policy = SimpleNamespace(mode=4)
    packed = bi.IntegerLayer(layer,grid,{4:1.,8:1.},policy)
    check(packed.packed.shape==(3,64) and not packed.packed[:,33:].any()
          and not (packed.packed[:,32]>>4).any(), "nonzero padding")
    for policy.mode in (4,8):
        t = (torch.arange(65,device="cuda")%16-8).float().view(1,-1)
        check(torch.equal(layer(t),packed(t)), "partial group mismatch")


def layer_checks(net, grids, selector):
    from benchmarks import brain_integer as bi
    code_checks()
    rows = []
    rng = torch.Generator(device="cuda").manual_seed(120)
    for name in selector.layers:
        original = net.get_submodule(name)
        layer = bi.IntegerLayer(original,grids[name+".weight"],selector.scales[0][name],selector)
        shape = (1,original.in_channels,13,17) if layer.conv else (1,original.in_features)
        for (stage,key),scales in selector.unique.items():
            layer.scales = {b:fp32(x) for b,x in scales[name].items()}
            for bits in (4,8):
                selector.mode = bits
                scale = layer.scales[bits]
                bound = 1<<(bits-1)
                x = torch.randn(shape,device="cuda",generator=rng)*(scale*bound)
                ref = original(torch.fake_quantize_per_tensor_affine(x,scale,0,-bound,bound-1))
                actual = layer(x)
                rel = float((actual-ref).norm()/ref.norm().clamp_min(1e-12))
                check(rel<5e-5, f"synthetic mismatch {name} {stage} {key} {bits} {rel}")
                rows.append(dict(layer=name,stage=stage,scale_key=key,bits=bits,scale_value=scale,
                                 relative_l2=rel,k=layer.k,n=layer.n,kind="conv" if layer.conv else "linear"))
    return rows


def elapsed(fn):
    pairs = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(3)]
    for a,b in pairs:
        a.record()
        out = fn()
        b.record()
        del out
    pairs[-1][1].synchronize()
    return statistics.median(a.elapsed_time(b) for a,b in pairs)


def breakdown(layers, selector, name, rows):
    def probe(key,layer,args):
        j = selector.j
        if layer.policy.mode!=8:
            return
        x = args[0]
        for bits in (4,8):
            scale = layer.scales[bits]
            q = quantize(x,bits,scale)
            product(layer,x,q,bits,scale)
            pack_ms = elapsed(lambda:quantize(x,bits,scale))
            dot_ms = elapsed(lambda:product(layer,x,q,bits,scale))
            rows.append(dict(policy=name,call0=j,stage=selector.calls[j]["stage"],layer=key,bits=bits,
                             elements=x.numel(),code_bytes=q.numel(),quantize_pack_ms=pack_ms,product_ms=dot_ms))
    stack = ExitStack()
    for key,layer in layers.items():
        h = layer.register_forward_pre_hook(lambda m,a,n=key:probe(n,m,a))
        stack.callback(h.remove)
    return stack
