"""Calibrate weight-only GPTQ on three train-split brain reconstruction trajectories."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import torch
import yaml

from brain_ddpm_scratch_v1 import reconstruct as m2
from brain_ddpm_scratch_v1.config import load_config, volume_path
from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import coarse_refine, draw_noise
from unet_gptq.quantization.conv_gptq import Conv2dGPTQ
from unet_gptq.quantization.gptq import GPTQ, GPTQConfig, save_gptq_artifact
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL, load_source


@torch.inference_mode()
def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = load_config(args.config)
    protocol = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    paths = cfg["paths"]
    out = volume_path(cfg, args.out)
    if out.exists():
        raise FileExistsError(out)
    fp, source, net, alpha = load_source(cfg, protocol, args.weight_kind, "cuda")
    volumes = json.loads(paths["manifest"].read_text())["volumes"]
    train = [v for v in volumes if v["split"] == "train"]
    calibration_records = protocol.get("calibration_records")
    if (not isinstance(calibration_records, list) or len(calibration_records) != 3
            or any(type(i) is not int or not 0 <= i < len(train) for i in calibration_records)
            or len(set(calibration_records)) != 3):
        raise ValueError("Set calibration_records in the local protocol to three distinct train-split row indices")
    held_out = {v["group_id"] for v in volumes if v["split"] != "train"}
    seed, idx = protocol["seed"], protocol["slice_index"]
    acs, acceleration = cfg["data"]["acs_width"], cfg["reconstruction"]["acceleration"]
    quant = GPTQConfig(bits=4, group_size=64)
    collectors = {}
    for name, layer in net.named_modules():
        if isinstance(layer, torch.nn.Conv2d):
            collectors[name + ".weight"] = Conv2dGPTQ(layer, quant, max_patches_per_batch=64)
        elif isinstance(layer, torch.nn.Linear):
            collectors[name + ".weight"] = GPTQ(layer, quant)

    cases = []
    with ExitStack() as stack:
        for collector in collectors.values():
            stack.enter_context(collector.capture())
        for ri in calibration_records:
            v = train[ri]
            if v["group_id"] in held_out:
                raise ValueError("Calibration group overlaps an evaluation group")
            path = checked_path(paths["data_root"], v)
            shape = v["kspace_shape"][-2:]
            mask = m2.cartesian_mask(shape, acceleration, acs, seed, v["encoding_ky"])
            y = m2.read_observation(path, idx, mask).cuda()
            noise = draw_noise(seed, protocol["coarse_samples"], shape)
            result = coarse_refine(net, y, torch.from_numpy(mask).cuda(), acs_width=acs,
                                   alpha_bar=alpha, samples=protocol["coarse_samples"],
                                   sense_step=protocol["sense_step"], noise=noise)
            cases.append(dict(train_index=ri, group_id=v["group_id"], path=v["path"],
                              source_sha256=v["sha256"], slice_index=idx,
                              mask_sha256=hashlib.sha256(mask).hexdigest(),
                              noise_array_sha256=hashlib.sha256(noise).hexdigest(),
                              calls=[(row["stage"], row["t"]) for row in result.trace]))
            print(f"{args.weight_kind}: collected train {ri}, {len(result.trace)} calls", flush=True)
            del result, noise

    results = {}
    for name, collector in collectors.items():
        if collector.calibration_batches != sum(len(c["calls"]) for c in cases):
            raise ValueError(f"Missing trajectory inputs for {name}")
        results[name] = collector.quantize()
        collector.free()
    calibration = dict(description="All Conv2d and Linear weights on three train-split FP coarse/refine trajectories",
                       source=source, cases=cases, manifest_sha256=digest(paths["manifest"]),
                       seed=seed, sense_step=protocol["sense_step"], acs_width=acs, acceleration=acceleration,
                       samples=protocol["coarse_samples"], conv_patch_selection="uniform, up to 64 per call",
                       dtype="float32", torch_version=str(torch.__version__))
    files = save_gptq_artifact(fp, results, out, calibration=calibration)
    print(f"{len(results)} W4 layers saved to {files['manifest']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--weight-kind", required=True, choices=("model", "ema"))
    p.add_argument("--out", required=True)
    run(p.parse_args())
