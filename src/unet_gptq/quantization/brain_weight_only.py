"""Single-representation BF16 inference for the frozen E1-3 brain prior."""
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from unet_gptq.evaluation.brain_memory_inputs import HISTORY, W4, model_source
from unet_gptq.evaluation.paired import check, load

ARMS = dict(A="original_bf16", B="dense_w4_bf16", C="packed_w4")
DENSE_BYTES = 14265216
PACKED_BYTES = 4038624


def validate_grid(g, saved):
    codes = g["codes"].flatten(1)
    n, k = codes.shape
    idx, scales = g["group_index"], g["scales"]
    check(g["codes"].shape == saved.shape and codes.dtype == torch.int16
          and codes.min() >= -8 and codes.max() <= 7 and not g["zero_points"].any()
          and scales.shape == g["zero_points"].shape == (n, (k+63)//64)
          and scales.dtype == torch.float32 and torch.isfinite(scales).all() and (scales > 0).all()
          and torch.equal(idx, torch.arange(k)//64)
          and torch.equal(codes.float()*scales[:, idx], saved.flatten(1)), "G64 grid mismatch")
    return codes, scales.bfloat16()


def pad_grid(codes, scales):
    n, k = codes.shape
    u = (F.pad(codes, (0, -k % 64, 0, -n % 8)) + 8).byte()
    scale = F.pad(scales, (0, 0, 0, -n % 8), value=1)
    return (u[:, ::2] << 4) | u[:, 1::2], torch.stack((scale.T, torch.zeros_like(scale.T)), -1).contiguous()


class WeightOnly(nn.Module):
    def __init__(self, layer, arm, grid=None):
        super().__init__()
        check(arm in ARMS and isinstance(layer, (nn.Conv2d, nn.Linear)), "unsupported layer")
        self.arm = arm
        self.conv = isinstance(layer, nn.Conv2d)
        if self.conv:
            self.kernel, self.padding, self.stride = layer.kernel_size, layer.padding, layer.stride
            check(layer.groups == 1 and layer.dilation == (1,1) and layer.padding_mode == "zeros"
                  and (self.kernel, self.padding, self.stride) in (
                      ((3,3),(1,1),(1,1)), ((3,3),(1,1),(2,2)), ((1,1),(0,0),(1,1))),
                  "unsupported convolution")
        self.n, self.k = layer.weight.flatten(1).shape
        self.shape = tuple(layer.weight.shape)
        self.padded_n, self.padded_k = self.n + (-self.n % 8), self.k + (-self.k % 64)
        self.calls = self.packs = 0
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().bfloat16())
        if arm == "A":
            weight = layer.weight.detach().bfloat16()
        elif arm == "B":
            codes, scales = grid
            weight = (codes.float()*scales.float()[:, torch.arange(self.k)//64]).bfloat16().reshape(self.shape)
        else:
            return
        self.register_buffer("weight", weight)

    def pack(self, grid):
        check(self.arm == "C" and not self.packs, "unexpected packing")
        data, sz = pad_grid(*grid)
        self.register_buffer("tiles", torch.ops.aten._convert_weight_to_int4pack(data.cuda(), 2))
        self.register_buffer("scale_zero", sz.cuda())
        self.packs += 1
        check(self.tiles.nbytes*2 == self.padded_k*self.padded_n and
              self.scale_zero.shape == (self.padded_k//64, self.padded_n, 2), "packing error")

    def patch_rows(self, x):
        if self.conv:
            ph, pw = self.padding
            if ph or pw:
                x = F.pad(x, (pw,pw,ph,ph))
            patches = x.unfold(2,self.kernel[0],self.stride[0]).unfold(3,self.kernel[1],self.stride[1])
            b, _, h, w = patches.shape[:4]
            rows = patches.permute(0,2,3,1,4,5).reshape(-1,self.k)
            shape = (b,h,w)
        else:
            rows = x.reshape(-1,self.k)
            shape = x.shape[:-1]
        if self.k != self.padded_k:
            rows = F.pad(rows, (0,self.padded_k-self.k))
        return rows.contiguous(), shape

    def packed_product(self, x):
        rows, shape = self.patch_rows(x)
        y = torch.ops.aten._weight_int4pack_mm(rows, self.tiles, 64, self.scale_zero)[:, :self.n]
        if self.conv:
            return y.reshape(*shape,self.n).permute(0,3,1,2).contiguous()
        return y.reshape(*shape,self.n)

    def forward(self, x):
        x = x.bfloat16()
        if self.arm == "C":
            y = self.packed_product(x)
        elif self.conv:
            y = F.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        else:
            y = F.linear(x, self.weight)
        self.calls += 1
        if self.bias is not None:
            y = y + (self.bias[None,:,None,None] if self.conv else self.bias)
        return y


def storage_inventory(net):
    seen, rows = set(), []
    for path, mod in net.named_modules():
        tensors = dict(mod.named_parameters(recurse=False, remove_duplicate=False))
        tensors.update(mod.named_buffers(recurse=False, remove_duplicate=False))
        tensors.update((k,v) for k,v in vars(mod).items() if isinstance(v,torch.Tensor))
        for k, v in tensors.items():
            st = v.untyped_storage()
            key = (str(v.device), st.data_ptr())
            role = k if isinstance(mod, WeightOnly) or k == "frequencies" else "normalization"
            rows.append(dict(name=f"{path}.{k}", role=role, device=str(v.device), dtype=str(v.dtype),
                             shape=list(v.shape), logical=v.nbytes, unique=0 if key in seen else st.nbytes()))
            seen.add(key)
    return rows


def validate_storage(arm, inventory):
    expected = ({"tiles":3589888, "scale_zero":448736} if arm == "C" else {"weight":DENSE_BYTES})
    expected["frequencies"] = 96
    check(all(r["device"].startswith("cuda") and r["role"] in {*expected,"normalization","bias"}
              and r["dtype"] == {"frequencies":"torch.float32","tiles":"torch.int32"}.get(r["role"],"torch.bfloat16")
              and r["logical"] == r["unique"] for r in inventory), "mixed representation")
    for r, size in expected.items():
        check(sum(x["unique"] for x in inventory if x["role"] == r) == size, "storage mismatch "+r)
    check(sum(x["unique"] for x in inventory) == sum(expected.values()) + 16178*2, "extra model storage")


def build(arm):
    _, _, net, alpha, _, _ = model_source()
    targets = {n+".weight":m for n,m in net.named_modules() if isinstance(m,(nn.Conv2d,nn.Linear))}
    old = load(HISTORY/"setup.json")["layer_checks"]
    check(arm in ARMS and len(targets) == 55 and targets.keys() == old.keys()
          and sum(isinstance(m,nn.Conv2d) for m in targets.values()) == 39, "target mismatch")
    grids = {}
    if arm != "A":
        meta = load(W4/"manifest.json")
        state, codes = [torch.load(W4/f, map_location="cpu", weights_only=True)
                        for f in ("weights_w4.pt","quantization.pt")]
        check(targets.keys() == codes.keys() == set(meta["quantized_parameters"]) == meta["layers"].keys()
              and state.keys() == net.state_dict().keys()
              and all(torch.equal(v,state[n]) for n,v in net.state_dict().items() if n not in targets),
              "W4 coverage or common parameters")
        for n in targets:
            cfg = meta["layers"][n]["config"]
            check(cfg["symmetric"] and cfg["bits"] == 4 and cfg["group_size"] == 64, "bad grid config")
            grids[n] = validate_grid(codes[n], state[n])
    start = perf_counter()
    layers = {}
    for n,m in targets.items():
        layer = WeightOnly(m, arm, grids.get(n))
        check(all(getattr(layer,k) == old[n][k] for k in ("n","k","padded_n","padded_k")), "layer geometry")
        net.set_submodule(n.removesuffix(".weight"),layer)
        layers[n] = layer
    # Cast only learned parameters. The FP32 sinusoidal basis stays untouched.
    for p in net.parameters():
        p.data = p.data.bfloat16()
    check(net.time_embedding.frequencies.dtype == torch.float32, "frequency dtype")
    net.eval().cuda()
    torch.cuda.synchronize()
    converted = perf_counter()
    if arm == "C":
        for name,layer in layers.items():
            layer.pack(grids[name])
        torch.cuda.synchronize()
    metrics = dict(convert_upload_s=converted-start, pack_s=perf_counter()-converted if arm=="C" else 0.)
    inventory = storage_inventory(net)
    validate_storage(arm, inventory)
    return net, layers, alpha, inventory, metrics


@torch.inference_mode()
def verify_layers():
    _, dense, _, _, _ = build("B")
    _, packed, _, _, _ = build("C")
    rng = torch.Generator(device="cuda").manual_seed(71)
    checks = []
    for name, b in dense.items():
        c = packed[name]
        shape = (1,b.shape[1],13,17) if b.conv else (1,b.k)
        x = torch.randn(shape,dtype=torch.bfloat16,device="cuda",generator=rng)
        ref, value = b(x).float(), c(x).float()
        err = float((value-ref).norm()/ref.norm().clamp_min(1e-12))
        check(err < .02 and ref.shape == value.shape and c.packs == 1, "layer mismatch "+name)
        checks.append(dict(name=name, relative_l2=err, n=b.n, k=b.k, padded_n=b.padded_n,
                           padded_k=b.padded_k, shape=b.shape, dtype="BF16", calls=1))
    return checks
