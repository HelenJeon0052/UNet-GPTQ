"""Packed W4 + A4/A8 integer products for the single-slice brain benchmark."""
import math
import struct

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

BACKEND = "Triton packed W4, packed A4 or INT8 A8; INT8 dot, INT32 group sums, FP32 rescale"


@triton.jit
def _quantize(X, Q, inverse_scale, size, BITS: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + off, off < size, other=0)
    limit: tl.constexpr = 1 << (BITS - 1)
    q = tl.minimum(tl.maximum(libdevice.rint(x * inverse_scale), -limit), limit - 1).to(tl.int8)
    if BITS == 4:
        lo, hi = tl.split(q.reshape((BLOCK // 2, 2)))
        packed = (lo.to(tl.uint8) & 15) | (hi.to(tl.uint8) << 4)
        byte = tl.program_id(0) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
        tl.store(Q + byte, packed, byte * 2 < size)
    else:
        tl.store(Q + off, q, off < size)


@triton.jit
def _nibble(value, index):
    bits = ((value.to(tl.int32) >> (4 * (index & 1))) & 15)
    return ((bits ^ 8) - 8).to(tl.int8)


@triton.jit
def _product(Q, W, Scales, Bias, Y, act_scale,
             H: tl.constexpr, WIDTH: tl.constexpr, OH: tl.constexpr, OW: tl.constexpr,
             K: tl.constexpr, N: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
             STRIDE: tl.constexpr, PAD: tl.constexpr, BITS: tl.constexpr,
             CHANNELS: tl.constexpr, PIXELS: tl.constexpr):
    # One output tile in NCHW order. K follows the original GPTQ C,Kh,Kw layout.
    n = tl.program_id(1) * CHANNELS + tl.arange(0, CHANNELS)
    m = tl.program_id(0) * PIXELS + tl.arange(0, PIXELS)
    groups: tl.constexpr = triton.cdiv(K, 64)
    subtotal = tl.full((CHANNELS, PIXELS), 0, tl.float32)
    for group in range(groups):
        k = group * 64 + tl.arange(0, 64)
        wbyte = tl.load(W + n[:, None] * (groups * 32) + k[None, :] // 2,
                        n[:, None] < N, other=0)
        w = _nibble(wbyte, k[None, :])
        y = (m // OW * STRIDE - PAD)[None, :] + (k // KW % KH)[:, None]
        x = (m % OW * STRIDE - PAD)[None, :] + (k % KW)[:, None]
        offset = ((k // (KH * KW))[:, None] * H + y) * WIDTH + x
        valid = ((k < K)[:, None] & (m < OH * OW)[None, :] &
                 (y >= 0) & (y < H) & (x >= 0) & (x < WIDTH))
        if BITS == 4:
            a = _nibble(tl.load(Q + offset // 2, valid, other=0), offset)
        else:
            a = tl.load(Q + offset, valid, other=0).to(tl.int8)
        dots = tl.dot(w, a, out_dtype=tl.int32)
        scale = tl.load(Scales + n * groups + group, n < N, other=0)
        subtotal += dots.to(tl.float32) * scale[:, None]
    bias = tl.load(Bias + n, n < N, other=0)
    dst = n[:, None] * (OH * OW) + m[None, :]
    tl.store(Y + dst, subtotal * act_scale + bias[:, None], (n < N)[:, None] & (m < OH * OW)[None, :])


class IntegerLayer(torch.nn.Module):
    def __init__(self, layer, grid, scales, policy):
        super().__init__()
        self.conv = isinstance(layer, torch.nn.Conv2d)
        if self.conv:
            if (layer.groups != 1 or layer.dilation != (1, 1) or layer.padding_mode != "zeros"
                    or layer.stride[0] != layer.stride[1] or layer.padding[0] != layer.padding[1]):
                raise ValueError("Unsupported convolution layout")
            self.kh, self.kw = layer.kernel_size
            self.stride, self.pad = layer.stride[0], layer.padding[0]
        else:
            self.kh, self.kw, self.stride, self.pad = 1, 1, 1, 0
        codes = grid["codes"].reshape(layer.weight.size(0), -1)
        self.n, self.k = codes.shape
        groups = grid["group_index"]
        if (not torch.equal(groups, torch.arange(self.k) // 64) or grid["zero_points"].any()
                or codes.min() < -8 or codes.max() > 7 or not torch.equal(
                    codes.float() * grid["scales"][:, groups], layer.weight.detach().cpu().flatten(1))):
            raise ValueError("Integer grid does not reproduce the frozen W4 weight")
        codes = torch.nn.functional.pad(codes, (0, -self.k % 64)).to(torch.uint8)
        self.register_buffer("packed", ((codes[:, ::2] & 15) | (codes[:, 1::2] << 4)).contiguous().cuda())
        self.register_buffer("group_scales", grid["scales"].float().contiguous().cuda())
        self.register_buffer("bias", layer.bias.detach() if layer.bias is not None else
                             torch.zeros(self.n, device=layer.weight.device))
        # PyTorch casts the scalar scale to FP32 before taking its reciprocal.
        self.scales = {int(bits): struct.unpack("f", struct.pack("f", value))[0]
                       for bits, value in scales.items()}
        if set(self.scales) != {4, 8} or not all(math.isfinite(s) and s > 0 for s in self.scales.values()):
            raise ValueError("Invalid frozen activation scales")
        self.policy = policy

    def forward(self, x):
        if x.size(0) != 1 or x.ndim != (4 if self.conv else 2) or x.dtype != torch.float32:
            raise ValueError("Expected one FP32 feature map or time embedding")
        h, w = x.shape[-2:] if self.conv else (1, 1)
        oh = (h + 2 * self.pad - self.kh) // self.stride + 1
        ow = (w + 2 * self.pad - self.kw) // self.stride + 1
        bits = self.policy.mode
        scale = self.scales[bits]
        size = x.numel()
        dtype = torch.uint8 if bits == 4 else torch.int8
        q = torch.empty((size * bits + 7) // 8, dtype=dtype, device=x.device)
        _quantize[(triton.cdiv(size, 512),)](x.contiguous(), q, 1 / scale, size, bits, 512)
        out = x.new_empty((1, self.n, oh, ow) if self.conv else (1, self.n))
        pixels = 64 if oh * ow >= 64 else 32
        _product[(triton.cdiv(oh * ow, pixels), triton.cdiv(self.n, 32))](
            q, self.packed, self.group_scales, self.bias, out, scale, h, w, oh, ow, self.k, self.n,
            self.kh, self.kw, self.stride, self.pad, bits, 32, pixels)
        return out


class IntegerPolicy:
    """Install packed layers once, validating both precisions outside the timer."""
    def __init__(self, net, grids, scales):
        self.mode = 4
        self.checks = {}
        targets = {n: m for n, m in net.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))}
        if set(targets) != set(scales) or {n + ".weight" for n in targets} != set(grids):
            raise ValueError("Integer and calibrated activation sites differ")
        generator = torch.Generator(device="cuda").manual_seed(120)
        for name, layer in targets.items():
            new = IntegerLayer(layer, grids[name + ".weight"], scales[name], self)
            shape = (1, layer.in_channels, 13, 17) if new.conv else (1, layer.in_features)
            for bits in (4, 8):
                self.mode = bits
                scale = new.scales[bits]
                bound = 1 << (bits - 1)
                x = torch.randn(shape, device="cuda", generator=generator) * (scale * bound)
                reference = layer(torch.fake_quantize_per_tensor_affine(x, scale, 0, -bound, bound - 1))
                actual = new(x)
                error = float((actual - reference).norm() / reference.norm().clamp_min(1e-12))
                if not error < 5e-5:
                    raise RuntimeError(f"{name} A{bits} integer output relative L2: {error}")
                self.checks.setdefault(name, {})[bits] = error
            net.set_submodule(name, new)
