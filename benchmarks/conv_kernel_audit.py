"""Read the kernel symbols of replayed CUDA graphs on real convolution inputs."""
import csv
import ctypes
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F


def capture_nodes(operation, dot, driver):
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        value = operation()
    graph.replay()
    torch.cuda.synchronize()
    status = driver.cuGraphDebugDotPrint(ctypes.c_void_p(graph.raw_cuda_graph()), os.fsencode(dot), 0)
    if status:
        raise RuntimeError(f"cuGraphDebugDotPrint returned {status}")
    symbols = re.findall(r'shape="octagon" label="\d+\n([^\n]+)\n"', dot.read_text())
    if not symbols:
        raise RuntimeError(f"No CUDA kernel nodes in {dot}")
    return value, symbols


def audit(sample, convs, out, provenance):
    driver = ctypes.CDLL("libcuda.so.1")
    dots = out / "dot"
    dots.mkdir()
    rows = []
    for mode in ("dense_bf16", "packed_int4"):
        seen = Counter()

        def inspect(name, module, inputs, eager):
            call = seen[name]
            seen[name] += 1
            if call not in (0, 100):
                return
            stage = "coarse" if call == 0 else "refine"
            prefix = f"{mode}-{stage}-{name}"
            x = inputs[0]
            # Record eager ATen dispatcher names as an independent check on the graph nodes.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                checked = module.forward(x)
            eager_ops = sorted({event.key for event in profile.key_averages() if event.key.startswith("aten::")})
            if not torch.equal(eager, checked):
                raise RuntimeError(f"Eager profiling changed output for {prefix}")
            # Call forward directly so the inspection hook cannot re-enter itself.
            replay, kernels = capture_nodes(lambda: module.forward(x), dots / f"{prefix}.dot", driver)
            if not torch.equal(eager, replay):
                raise RuntimeError(f"Graph replay differs from eager output for {prefix}")
            if module.use_packed:
                patches, _ = module.patch_rows(x.bfloat16())
                operation = lambda: module.packed_mm(patches)
            else:
                operation = lambda: F.conv2d(x.bfloat16(), module.weight, stride=module.stride,
                                             padding=module.padding)
            _, core = capture_nodes(operation, dots / f"{prefix}-core.dot", driver)
            if Counter(core) - Counter(kernels):
                raise RuntimeError(f"Isolated compute path differs from full layer for {prefix}")
            rows.append(dict(mode=mode, stage=stage, call=call + 1, layer=name,
                             input_shape=list(x.shape), input_stride=list(x.stride()),
                             weight_shape=list(module.weight.shape), conv_stride=module.stride,
                             logical_k=module.k, padded_k=module.padded_k, padded_n=module.padded_n,
                             eager_ops=eager_ops, core_symbols=core, full_symbols=kernels, graph=f"dot/{prefix}.dot"))

        with ExitStack() as stack:
            for name, module in convs.items():
                stack.callback(module.register_forward_hook(partial(inspect, name)).remove)
            sample(mode)
        if set(seen.values()) != {120} or len(seen) != len(convs):
            raise RuntimeError("Incomplete trajectory")
        print(f"{mode}: audited {len(convs)} convolutions at first coarse and first refine", flush=True)
    symbols = sorted({s for row in rows for s in row["full_symbols"]})
    demangled = subprocess.run(["c++filt"], input="\n".join(symbols) + "\n", text=True,
                               capture_output=True, check=True).stdout.splitlines()
    catalog = dict(zip(symbols, demangled, strict=True))
    with (out / "kernel-symbols.json").open("x") as f:
        json.dump(dict(provenance=provenance, torch_version=str(torch.__version__),
                       torch_git_version=torch.version.git_version, cuda_build=torch.version.cuda,
                       cudnn_version=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                       compute_capability=torch.cuda.get_device_capability(),
                       implementation_sha256=hashlib.sha256(Path(__file__).with_name("brain_packed_slice.py").read_bytes()).hexdigest(),
                       samples=rows, demangled=catalog, full_reconstructions_match=True), f, indent=2)
    with (out / "layer-kernels.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("layer", "mode", "stage", "input_shape", "weight_shape", "eager_aten_ops", "compute_path_kernels", "full_graph"))
        for row in rows:
            writer.writerow((row["layer"], row["mode"], row["stage"], row["input_shape"], row["weight_shape"],
                             " | ".join(row["eager_ops"]), " | ".join(catalog[s] for s in row["core_symbols"]), row["graph"]))
