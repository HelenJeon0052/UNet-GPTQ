"""M3-4 definitions shared by the read-only audit and statistical analysis."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

from unet_gptq.evaluation.paired import check, load, read_csv, table, write_json

COHORTS = ("combined", "additional", "pilot8", "pilot_other", "pilot_all")
BRANCHES = ("zf", "coarse_fp", "coarse_w4", "refined_fp", "refined_w4")
METRICS = ("roi_nmse", "roi_ssim", "hf_nmse", "gradient_nmse", "contrast_err",
           "contrast", "hf_energy_ratio", "hf_ratio_err")
GLOBAL = ("magnitude_nmse", "ssim", "dc_residual", "hf_nmse", "gradient_nmse",
          "hf_energy_ratio", "hf_ratio_err")
FAILURES = ("common", "w4_only", "fp_only", "both_pass")
ROOT = Path(__file__).resolve().parents[4]
M0 = ROOT/"scratch/brain-data/cohort/manifest.json"
PROTOCOL = ROOT/"configs/brain-coarse-refine.yaml"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def token(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def unique(rows, key):
    out = {}
    for r in rows:
        k = key(r)
        check(k not in out, "duplicate key " + token(k))
        out[k] = r
    return out


def group(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return dict(groups)


def subset(rows, cohort):
    check(cohort in COHORTS, "unknown cohort")
    return [r for r in rows if cohort == "combined" or cohort == r["cohort"]
            or (cohort == "pilot_all" and r["cohort"].startswith("pilot"))]


def sign(x):
    return "positive" if x > 0 else "negative" if x < 0 else "tie"


def failure(z, f, w):
    return {(True, True): "common", (False, True): "w4_only",
            (True, False): "fp_only", (False, False): "both_pass"}[f > z, w > z]


def area(n):
    check(n > 0, "empty area")
    return "small" if n <= 64 else "medium" if n <= 1024 else "large"


def count(rows):
    return len({r["group"] for r in rows}), len({r["key"] for r in rows}), len(rows)
