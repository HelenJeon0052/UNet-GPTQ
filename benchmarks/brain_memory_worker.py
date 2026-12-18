"""E1-3 child. Run through brain_memory.py in a new interpreter per arm and slice."""
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"stratch/brain_ddpm_scratch_v1/src")]
os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                  OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", MPLCONFIGDIR="/tmp/unet-roi-mpl")
os.umask(0o077)

import h5py
import numpy as np
import torch

from brain_ddpm_scratch_v1.data import ifft2c
from brain_ddpm_scratch_v1.train import digest
from unet_gptq.diffusion.brain_coarse_refine import coarse_refine
from unet_gptq.evaluation.brain_memory_inputs import RAW, fingerprint, replay, m2
from unet_gptq.evaluation.paired import check, load, write_json
from unet_gptq.evaluation.roi_eval import ssim_maps, mean_ssim
from unet_gptq.quantization.brain_weight_only import ARMS, build, verify_layers, storage_inventory


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    check(torch.cuda.device_count() == 1, "single visible device required")
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    check("5050 Laptop" in props.name and torch.cuda.is_bf16_supported() and
          torch.cuda.get_allocator_backend() == "native", "unsupported GPU/allocator")
    return dict(gpu=props.name, device_uuid=str(props.uuid), capacity=props.total_memory,
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                allocator=torch.cuda.get_allocator_backend(), workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                alloc_conf=os.getenv("PYTORCH_ALLOC_CONF",os.getenv("PYTORCH_CUDA_ALLOC_CONF")),
                python=sys.version, numpy=np.__version__, deterministic=True, tf32=False, cudnn_benchmark=False,
                ops=[str(op.default._schema) for op in (torch.ops.aten._convert_weight_to_int4pack,
                                                       torch.ops.aten._weight_int4pack_mm)])


def publish(path, obj):
    temp = path.with_suffix(".partial")
    write_json(temp, obj)
    check(not path.exists(), "worker result exists")
    temp.rename(path)


def snapshot(phase, repeat=0):
    torch.cuda.synchronize()
    return dict(phase=phase, repeat=repeat, end_allocated=torch.cuda.memory_allocated(),
                end_reserved=torch.cuda.memory_reserved())


def measure(stages, phase, fn, repeat=0):
    row = snapshot(phase, repeat)
    for name in ("allocated","reserved"):
        row["before_"+name] = row.pop("end_"+name)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    row["seconds"] = perf_counter()-start
    row.update(snapshot(phase, repeat))
    for name, peak in (("allocated",torch.cuda.max_memory_allocated()),("reserved",torch.cuda.max_memory_reserved())):
        row["peak_"+name] = peak
        row["extra_"+name] = peak-row["before_"+name]
    stages.append(row)
    return result


def quality(c, arrays, y, mask):
    path = RAW / c["file"]
    check(path.stat().st_mtime_ns == c["mtime"], "H5 changed")
    with h5py.File(path, "r") as h:
        full = torch.from_numpy(h["kspace"][8].astype(np.complex64))
    image, sens, scale = [torch.as_tensor(arrays[k]) for k in ("image","sensitivity","scale")]
    ref = (sens.conj()*ifft2c(full)).sum(0)/scale
    check(ref.shape == image.shape and torch.isfinite(ref).all(), "invalid reference")
    measured = y/scale
    residual = m2.encode(image,sens,mask)-measured
    _, maps = ssim_maps(ref.abs().numpy(), {"x": image.abs().numpy()})
    denom = ref.abs().double().square().sum()
    return dict(reference=fingerprint(ref.numpy()),
                magnitude_nmse=float((ref.abs()-image.abs()).double().square().sum()/denom) if denom else None,
                complex_nmse=float((ref-image).abs().double().square().sum()/denom) if denom else None,
                ssim=mean_ssim(maps["x"]), dc=float(residual.cdouble().norm()/measured.cdouble().norm()))


@torch.inference_mode()
def run(folder, job, env):
    out = folder.parent
    key, arm = job["case"], job["arm"]
    inputs = load(out/"inputs.json")
    c = inputs["cases"][key]
    check(digest(out/"inputs.json") == job["inputs"] and env == load(out/"environment.json")["cuda"],
          "environment/input drift")
    cpu_y, cpu_m, cpu_noise, old = replay(out,key,inputs)
    stages = [snapshot("T0")]
    net,layers,alpha,inventory,timing = measure(stages,"T1",lambda:build(arm))
    check(fingerprint(alpha.numpy()) == inputs["alpha"], "schedule mismatch")
    y, m, noise, alpha = [v.cuda() for v in (cpu_y,cpu_m,cpu_noise,alpha)]
    opts = dict(acs_width=24, alpha_bar=alpha, samples=1, sense_step=.8, noise=noise, diagnostics=False)
    def denoise(x,t):
        return net(x.bfloat16(), t).float()
    def sample():
        return coarse_refine(denoise, y, m, **opts)
    def measured(phase, fn, repeat=0):
        for l in layers.values():
            l.calls = 0
        result = measure(stages,phase,fn,repeat)
        counts = {l.calls for l in layers.values()}
        check(counts == {1 if phase=="T3" else 120} and all(l.packs == int(arm=="C")
              and l.arm == arm for l in layers.values()), "coverage or repacking")
        stages[-1].update(calls_per_layer=counts.pop(), layers=len(layers), runtime_packs=0)
        if phase != "T3":
            check(result.trace == c["trace"], "trace mismatch")
        return result
    warm = measured("warmup",sample)
    del warm
    stages.append(snapshot("T2"))
    x, t = noise[0].unsqueeze(0), torch.tensor([999],device="cuda")
    eps = measured("T3",lambda:denoise(x,t))
    check(eps.dtype == torch.float32 and eps.shape == x.shape and np.isfinite(eps.cpu().numpy()).all(), "T3")
    del eps, x, t
    baseline = None
    proofs = []
    for repeat in range(1,4):
        r = measured("T4",sample,repeat)
        arrays = {k:getattr(r,k).cpu().numpy() for k in ("image","coarse","zero_filled","sensitivity","scale")}
        del r
        stages.append(snapshot("T5",repeat))
        check(all(np.isfinite(v).all() for v in arrays.values()), "nonfinite output")
        proof = {k:fingerprint(v) for k,v in arrays.items()}
        if baseline is None:
            baseline = arrays
        else:
            check(proof == proofs[0], "output changed during repetition")
        proofs.append(proof)
    check(storage_inventory(net) == inventory, "storage changed")
    if arm != "A":
        with np.load(old,allow_pickle=False) as data:
            prior = data[{"B":"dense_bf16","C":"packed_int4"}[arm]]
            if not np.array_equal(prior,baseline["image"]):
                diff = np.abs(prior-baseline["image"])
                raise ValueError(f"historical mismatch max={diff.max()} rel={np.linalg.norm(diff)/np.linalg.norm(prior)}")
    scores = quality(c,baseline,cpu_y,cpu_m)
    with (folder/"image.npy").open("xb") as f:
        np.save(f,baseline["image"],allow_pickle=False)
    common = {k:inputs[k] for k in ("fp","grid","w4","alpha")}
    common.update({k:c[k] for k in ("source","mask","noise","observation","shape")})
    return dict(**job, schema_version=1, status="success", role=c["role"], process_id=os.getpid(),
                name=ARMS[arm], device_uuid=env["device_uuid"], provenance=common, storage=inventory,
                stages=stages, quality=scores, proofs=proofs, historical_match=True if arm!="A" else None,
                resident_inputs=sum(x.nbytes for x in (y,m,noise,alpha)), **timing,
                issues=[k+" undefined denominator" for k,v in scores.items() if v is None])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        environment = configure()
        if len(sys.argv) == 3 and sys.argv[2] == "--verify":
            data = dict(cuda=environment, checks=verify_layers())
            publish(folder/"verified.json",data)
            print("Verified layers",len(data["checks"]),"max relative L2",max(r["relative_l2"] for r in data["checks"]))
        else:
            publish(folder/"result.json",run(folder,load(folder/"job.json"),environment))
    except Exception as e:
        reason = "OOM" if isinstance(e,torch.OutOfMemoryError) else "UNSUPPORTED" if isinstance(e,NotImplementedError) else type(e).__name__
        publish(folder/"error.json",dict(status=reason,issue=str(e)))
        raise
