"""Read-only snapshot of the five local validation inputs used by brain_packed_slice."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from brain_ddpm_scratch_v1.data import checked_path
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.evaluation.m4_plan import verify_trace
from unet_gptq.evaluation.paired import check, load, write_json
from unet_gptq.train.brain_fp import DEFAULT_PROTOCOL, draw_noise, file_noise, load_source, m2

ROOT = DEFAULT_PROTOCOL.parents[1]
TRIAL = ROOT / "scratch/brain-data/local-100k"
CONFIG = TRIAL / "local.yaml"
W4 = TRIAL / "w4-g64/model"
HISTORY = TRIAL / "w4-g64/slice-packed-bf16/model"
BASE = TRIAL / "recon/coarse-refine-fp-seed1"
RAW = Path("/mnt/d/_fastMRI")


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def model_source():
    # Resolve only the read-only local paths used by load_source. No training stage launch.
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / "scratch"
    check(cfg["stage"] == "brain_ddpm_scratch_v1" and cfg["data"]["acs_width"] == 24
          and Path(cfg["storage"]["volume_root"]) == root, "local config mismatch")
    paths = cfg["paths"]
    for k, expected in (("manifest", root / "brain-data/cohort/manifest.json"),
                        ("run_dir", TRIAL / "run"), ("recon_dir", TRIAL / "recon"),
                        ("data_root", root / "brain-data/raw")):
        check((root / paths[k]).resolve() == expected, "unexpected local path")
        paths[k] = expected
    p = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    check((p["sampler"], p["split"], p["seed"], p["coarse_samples"], p["sense_step"],
           p["slice_index"], p["setup_record"], p["evaluation_records"]) ==
          ("coarse_refine", "val", 1, 1, .8, 8, 0, [8, 16, 24, 32]), "wrong protocol")
    fp, selection, net, alpha = load_source(cfg, p, "model", "cpu")
    return fp, selection, net, alpha, paths["manifest"], p


def archive_inputs(case):
    stem = f"val{case['record']}-s8"
    base, old = BASE / (stem+".npz"), HISTORY / (stem+".npz")
    with np.load(base, allow_pickle=False) as z:
        prior = json.loads(z["metadata"].item())
        mask = m2.binary_mask(z["mask"], case["shape"][-2:])
    noise_path, noise = file_noise(None, BASE, 1, 1, mask.shape)
    historical = load(HISTORY / (stem+".json"))
    with np.load(old, allow_pickle=False) as z:
        check(np.array_equal(mask, z["mask"]), "historical mask mismatch")
    check(historical["paired"]["role"] == case["role"] and
          all(prior[k] == historical[k] for k in ("record_index", "slice_index", "source_sha256",
                                                  "mask_sha256", "noise_sha256")), "historical pair mismatch")
    check(prior["mask_sha256"] == fingerprint(mask) and prior["noise_sha256"] == digest(noise_path)
          and noise.dtype == np.float32, "replay mismatch")
    verify_trace(prior["trace"])
    trace = [{k: x[k] for k in ("stage", "sample", "draw", "t", "applied_noise_variance")}
             for x in prior["trace"]]
    return prior, mask, noise, trace, old, base


def freeze(out):
    fp, sel, net, alpha, manifest, protocol = model_source()
    w = load(W4 / "manifest.json")
    old = load(HISTORY / "setup.json")
    # The archived timing setup predates the explicit training calibration list.
    calibrated = [c["train_index"] for c in w["calibration"]["cases"]]
    check(calibrated == protocol["calibration_records"] and
          dict(old["protocol"], calibration_records=old["protocol"].get("calibration_records", calibrated))
          == protocol and w["calibration"]["manifest_sha256"] == digest(manifest), "protocol mismatch")
    check(old["source"] == w["calibration"]["source"] == sel
          and old["weight_kind"] == "model" and sel["sha256"] == protocol["selected_fp_sha256"]
          == w["fp_checkpoint_sha256"] == digest(fp)
          and digest(fp.parent / sel["source_checkpoint"]) == sel["source_sha256"]
          and old["w4_sha256"] == w["w4_checkpoint_sha256"] == digest(W4 / "weights_w4.pt")
          and old["grid_sha256"] == w["quantization_parameters_sha256"] == digest(W4 / "quantization.pt")
          and w["method"] == "gptq" and w["weight_bits"] == 4 and not w["activation_quantization"]
          and sum(x.numel() for x in net.parameters()) == 7148786, "lineage mismatch")
    files = [CONFIG, manifest, DEFAULT_PROTOCOL, fp, fp.parent / "fp_selection.json",
             W4 / "manifest.json", W4 / "weights_w4.pt", W4 / "quantization.pt", HISTORY / "setup.json"]
    hashes = {str(f.relative_to(ROOT)): digest(f) for f in files}
    volumes = [v for v in load(manifest)["volumes"] if v["split"] == "val"]
    cases = {}
    for i, index in enumerate([protocol["setup_record"], *protocol["evaluation_records"]]):
        v = volumes[index]
        path = checked_path(RAW, v, verify_hash=True)
        key = "setup" if not i else f"s{i}"
        c = dict(record=index, role="evaluation" if i else "setup", source=v["sha256"],
                 shape=v["kspace_shape"][1:], file=v["path"], mtime=path.stat().st_mtime_ns)
        prior, mask, noise, trace, hist, base = archive_inputs(c)
        required = dict(record_index=index, slice_index=8, split="val", role=c["role"], weight_kind="model",
                        step=100000, checkpoint_sha256=sel["sha256"], source_sha256=c["source"],
                        manifest_sha256=digest(manifest), seed=1, coarse_samples=1, acs_width=24,
                        sense_step=.8, sampler="coarse_refine", training_timesteps=1000,
                        dc="proposal - step * A_adj(A(proposal)-target)", fft="centered-ortho",
                        refine_input="arithmetic mean of final post-DC coarse states", clip_x0=[-1,1])
        check(all(prior[k] == value for k,value in required.items()), "FP metadata mismatch")
        check(np.array_equal(mask, m2.cartesian_mask(mask.shape, 4, 24, 1, v["encoding_ky"]))
              and np.array_equal(noise, draw_noise(1, 1, mask.shape)), "mask or noise mismatch")
        y = m2.read_observation(path, 8, mask)
        check(list(y.shape) == c["shape"] and y.dtype == torch.complex64, "observations")
        c.update(mask=fingerprint(mask), noise=prior["noise_sha256"], observation=fingerprint(y.numpy()),
                 fp_npz=digest(base), old_npz=digest(hist), old_json=digest(hist.with_suffix(".json")),
                 trace=trace)
        # Cache only masked observations. References are created after inference.
        with (out / (key+".npy")).open("xb") as f:
            np.save(f, y.numpy(), allow_pickle=False)
        cases[key] = c
        print(key, c["shape"], "verified", flush=True)
    check(sorted(c["shape"] for k,c in cases.items() if k!="setup") ==
          [[4,512,213],[16,640,320],[16,640,320],[20,640,320]], "shape coverage")
    write_json(out / "inputs.json", dict(cases=cases, files=hashes, sizes={f.name:f.stat().st_size for f in files},
               fp=sel["sha256"], w4=old["w4_sha256"], grid=old["grid_sha256"], alpha=fingerprint(alpha.numpy()),
               reference="ACS sensitivity times full-grid inverse FFT divided by measured scale, CPU after T4"))


def replay(out, key, inputs):
    c = inputs["cases"][key]
    for rel, expected in inputs["files"].items():
        check(digest(ROOT / rel) == expected, "source changed")
    prior, mask, noise, trace, hist, base = archive_inputs(c)
    y = np.load(out / (key+".npy"), allow_pickle=False)
    check(fingerprint(y) == c["observation"] and list(y.shape) == c["shape"] and y.dtype == np.complex64
          and trace == c["trace"] and fingerprint(mask) == c["mask"] and prior["noise_sha256"] == c["noise"]
          and digest(hist) == c["old_npz"] and digest(base) == c["fp_npz"]
          and digest(hist.with_suffix(".json")) == c["old_json"], "case changed")
    return torch.from_numpy(y), torch.from_numpy(mask), torch.from_numpy(noise), hist


if __name__ == "__main__":
    import sys
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=False)
    freeze(directory)
