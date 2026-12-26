"""M4-S scale fitting and diagnostics on the unquantized W4 trajectory."""
from collections import defaultdict
import math

import numpy as np
import torch

from ...quantization.activation import ActivationInputs
from ..paired import check, table

SCOPES = ("layer", "stage", "logsnr")
METHODS = ("absmax", "percentile", "mse")
NAMES = tuple(f"{s}_{m}" for s in SCOPES for m in METHODS)
EDGES = (-4., -2., 0., 2., 4., 6.)
BITS = (4, 8)
CAP = 8192
QUANTILE = .9999


def partitions(trace, log_snr):
    check(len(trace) == len(log_snr) and np.isfinite(log_snr).all(), "invalid calibration trace")
    return dict(layer=["all"]*len(trace), stage=[c[0] for c in trace],
                logsnr=[f"s{i}" for i in np.searchsorted(EDGES, log_snr, side="right")])


def scale_fit(x, weights, bound):
    """Weighted nearest rank and signed histogram MSE. Empty tensors are invalid."""
    check(len(x) and x.shape == weights.shape and np.isfinite(x).all() and np.isfinite(weights).all()
          and (weights > 0).all() and np.isfinite(bound) and np.abs(x).max() <= bound, "bad sample")
    if bound == 0:
        return {method: {4: 1., 8: 1.} for method in METHODS}
    order = np.argsort(np.abs(x))
    mass = np.cumsum(weights[order], dtype=np.float64)
    cutoff = float(abs(x[order[np.searchsorted(mass, QUANTILE * mass[-1])]])) or bound
    cell = np.clip(((x.astype(float)/bound+1)*32768).astype(np.int64), 0, 65535)
    counts = np.bincount(cell, weights)
    used = counts > 0
    centers = np.bincount(cell, weights*x)[used]/counts[used]
    counts = counts[used]
    thresholds = np.unique(np.append(bound*np.exp2(np.linspace(-12, 0, 97)), cutoff))
    result = {name: {} for name in METHODS}
    for bits in BITS:
        limit = 2**(bits-1)-1
        def objective(t):
            step = t/limit
            y = np.clip(np.rint(centers/step), -limit-1, limit)*step
            return float(np.sum(counts*(centers-y)**2)), -float(t)
        best = min(thresholds, key=objective)
        result["absmax"][bits] = bound/limit
        result["percentile"][bits] = cutoff/limit
        result["mse"][bits] = float(best)/limit
    return result


def diagnostic(x, scale, bits):
    """Count actual clipped codes via PyTorch's cache mask (endpoints alone do not imply clipping)."""
    limit = 2**(bits-1)-1
    y, valid = torch.ops.aten.fake_quantize_per_tensor_affine_cachemask(x, scale, 0, -limit-1, limit)
    return ((x-y).square().sum(dtype=torch.float64), x.numel()-valid.count_nonzero(),
            y.numel()-y.count_nonzero())


def summary(key, totals):
    name, stage, bits = key[:3]
    n, signal, original_zero, error, saturated, zero = map(float, totals)
    check(n > 0 and all(map(math.isfinite, totals)) and min(signal, error, saturated, zero) >= 0
          and original_zero <= zero <= n and saturated <= n, "invalid diagnostics")
    return dict(method=name, stage=stage, bits=bits, elements=round(n), signal_sum=signal,
                error_sum=error, mse=error/n, sqnr_db=10*math.log10(signal/error) if signal and error else None,
                saturation=saturated/n, zero_code=zero/n, input_zero=original_zero/n,
                newly_zero=(zero-original_zero)/n)


def save_diagnostics(out, totals, exact):
    aggregate = defaultdict(lambda: np.zeros(6))
    layers = []
    for key, values in sorted(totals.items()):
        layers.append(dict(**summary(key, values), layer=key[3], scale_group=key[4]))
        aggregate[key[:3]] += values
    check(len(aggregate) == len(NAMES)*2*len(BITS), "incomplete stage diagnostics")
    prefix = "diagnostics_exact" if exact else "diagnostics"
    table(out/(prefix+"_layers.csv"), layers)
    table(out/(prefix+"_summary.csv"), [summary(k,v) for k,v in sorted(aggregate.items())])


def fit(samples, groups, baseline, out):
    """Fit per-layer tables from stratified samples, preserving full-input extrema."""
    scales = {name: defaultdict(dict) for name in NAMES}
    totals = defaultdict(lambda: np.zeros(6))
    for layer, sequence in samples.items():
        check(len(sequence) == 360, "missing layer observation")
        for scope, labels in groups.items():
            for group in sorted(set(labels)):
                selected = [(groups["stage"][i%120], obs) for i, obs in enumerate(sequence)
                            if labels[i%120] == group]
                bound = max(obs[1] for _, obs in selected)
                chunks = [obs[2] for _, obs in selected]
                x = np.concatenate(chunks)
                w = np.concatenate([np.full(len(z), size/len(z)) for _, (size, _, z) in selected])
                fitted = scale_fit(x, w, bound)
                if scope == "layer":
                    check(all(fitted["absmax"][b] == baseline[layer][str(b)] for b in BITS),
                          "layer extrema changed")
                for method in METHODS:
                    scales[scope+"_"+method][group][layer] = fitted[method]
                labels_by_element = np.repeat([stage == "coarse" for stage, _ in selected], list(map(len, chunks)))
                for stage, match in (("coarse", labels_by_element), ("refine", ~labels_by_element)):
                    if not match.any():
                        continue
                    z, wt = x[match], w[match]
                    common = (wt.sum(), (wt*z*z).sum(), wt[z == 0].sum())
                    for method in METHODS:
                        for bits, step in fitted[method].items():
                            lim = 2**(bits-1)-1
                            code = np.rint(z * np.float32(1/np.float32(step)))
                            y = np.clip(code, -lim-1, lim)*np.float32(step)
                            values = (*common, (wt*(z-y)**2).sum(), wt[(code < -lim-1)|(code > lim)].sum(),
                                      wt[code == 0].sum())
                            totals[scope+"_"+method, stage, bits, layer, group] += values
    save_diagnostics(out, totals, False)
    return scales


class CalibrationHooks(ActivationInputs):
    """Observe the W4-ref inputs, or apply a group-specific frozen table during profiling."""
    def __init__(self, net, trace, groups, *, scales=None, method=None):
        super().__init__(net)
        self.net = net
        self.trace, self.groups, self.bank, self.method = trace, groups, scales, method
        self.calls = 0
        self.samples = defaultdict(list)
        self.rng = np.random.default_rng(1)
        self.totals = {}
        self.energies = []

    def begin(self, t):
        self.j = self.calls % len(self.trace)
        check(self.trace[self.j][1] == t.item(), "unexpected timestep")
        self.calls += 1
        self.seen = set()
        self.pending = []
        if self.method:
            scope = self.method.split("_")[0]
            self.scales = self.bank[self.method][self.groups[scope][self.j]]

    def reference(self, x, t):
        self.begin(t)
        self.mode = "reference"
        y = self.net(x, t)
        check(self.seen == self.layers.keys(), "missing reference sites")
        self.energies.append(y.double().square().sum())
        if self.bank is None:
            maxima = torch.stack([q[2] for q in self.pending]).cpu().tolist()
            chunks = torch.cat([q[3] for q in self.pending]).cpu().numpy()
            start = 0
            for (layer, size, _, part), bound in zip(self.pending, maxima):
                end = start + part.numel()
                self.samples[layer].append((size, bound, chunks[start:end]))
                start = end
        return y

    def apply_input(self, name, module, args):
        check(name not in self.seen, "repeated activation site")
        self.seen.add(name)
        if self.method:
            return super().apply_input(name, module, args)
        x = args[0].detach()
        check(x.dtype == torch.float32 and x.numel() > 0, "expected FP32 site")
        n = x.numel()
        if self.bank is None:
            low, high = torch.aminmax(x)
            flat = x.reshape(-1)
            if n > CAP:
                # One uniform sample in each of CAP equal-width strata of the flat tensor.
                idx = ((np.arange(CAP)+self.rng.random(CAP))*(n/CAP)).astype(np.int64)
                flat = flat.index_select(0, torch.from_numpy(idx).to(x.device))
            self.pending.append((name, n, torch.maximum(-low, high.abs()), flat))
            return
        stage = self.groups["stage"][self.j]
        signal = x.square().sum(dtype=torch.float64)
        zeros = n-x.count_nonzero()
        for method in NAMES:
            group = self.groups[method.split("_")[0]][self.j]
            for bits in BITS:
                step = self.bank[method][group][name][bits]
                stats = diagnostic(x, step, bits)
                key = method, stage, bits, name, group
                values = torch.stack([signal, zeros, *stats])
                if key in self.totals:
                    self.totals[key][0] += n
                    self.totals[key][1].add_(values)
                else:
                    self.totals[key] = [n, values]

    def probe(self, x, t):
        """Called by m4_profile.profile_case in reference, A4, A8 order."""
        if self.mode == "reference":
            self.begin(t)
        else:
            self.seen = set()
        out = self.net(x, t)
        check(self.seen == self.layers.keys(), "incomplete quantization sites")
        return out
