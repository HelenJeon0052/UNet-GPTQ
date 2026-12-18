# Activations use post-training quantization (PTQ) with per-layer AbsMax scales.
# This module simulates quantization with floating-point tensors. It performs
# no INT4/INT8 arithmetic and does not compress activations in memory.

from contextlib import ExitStack
from functools import partial
import math

import torch


BACKEND = "W4 dequantized FP32, static per-layer activation fake quantization"


class ActivationInputs(ExitStack):
    """One hook per quantized weight. Shares frozen scales across both policies."""

    def __init__(self, net):
        super().__init__()
        self.layers = {name: layer for name, layer in net.named_modules()
                       if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))}
        self.maxima = {}
        self.scales = {}
        self.mode = "observe"

    def __enter__(self):
        super().__enter__()
        for name, layer in self.layers.items():
            handle = layer.register_forward_pre_hook(partial(self.apply_input, name))
            self.callback(handle.remove)
        return self

    def apply_input(self, name, module, args):
        x = args[0]
        if self.mode == "observe":
            low, high = torch.aminmax(x.detach())
            bound = torch.maximum(-low, high)
            if name in self.maxima:
                bound = torch.maximum(self.maxima[name], bound)
            self.maxima[name] = bound
        elif self.mode in (4, 8):
            limit = (1 << (self.mode - 1)) - 1
            return (torch.fake_quantize_per_tensor_affine(
                x, self.scales[name][self.mode], 0, -limit - 1, limit), *args[1:])
        elif self.mode != "reference":
            raise ValueError(f"Unknown activation mode {self.mode}")

    def freeze(self):
        if self.maxima.keys() != self.layers.keys():
            raise ValueError("Missing activation observations")
        for name, maximum in self.maxima.items():
            bound = maximum.item()
            if not math.isfinite(bound):
                raise ValueError(f"Nonfinite activation bound at {name}")
            self.scales[name] = {bits: bound / ((1 << (bits - 1)) - 1) if bound else 1.0
                                 for bits in (4, 8)}
        self.maxima.clear()
        self.mode = "reference"
