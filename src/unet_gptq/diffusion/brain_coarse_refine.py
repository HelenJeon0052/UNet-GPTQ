"""Respaced ancestral sampling for one complex slice on the brain prior's training grid."""
from dataclasses import dataclass
import math

import numpy as np
import torch

from brain_ddpm_scratch_v1.data import measured_calibration
from brain_ddpm_scratch_v1.reconstruct import adjoint, channels, complex_image, dc_update, encode


COARSE_STEPS = 100
REFINE_GRID = 500
REFINE_STEPS = 20


def spaced_grid(total, count):
    # Single-section improved_diffusion.space_timesteps, including its rounding rule.
    if count > total or count < 2:
        raise ValueError("Invalid respacing for the training grid")
    grid = []
    position = 0.
    for _ in range(count):
        grid.append(round(position))
        position += (total - 1) / (count - 1)
    return grid


def draw_shape(samples, spatial):
    if type(samples) is not int or samples < 1:
        raise ValueError("Expected a positive integer number of coarse samples")
    # One initial draw + one draw per p_sample call, even when the multiplier is zero.
    return (samples * (1 + COARSE_STEPS) + REFINE_STEPS, 2, *spatial)


def draw_noise(seed, samples, spatial):
    """CPU float32 innovations in call order; independent of any denoiser's RNG."""
    return np.random.Generator(np.random.PCG64(seed)).standard_normal(
        draw_shape(samples, spatial), dtype=np.float32)


@dataclass
class Reconstruction:
    coarse: torch.Tensor       # Mean of the final post-DC samples.
    image: torch.Tensor
    zero_filled: torch.Tensor
    sensitivity: torch.Tensor
    scale: torch.Tensor
    trace: list


@torch.inference_mode()
def coarse_refine(denoiser, observed, mask, *, acs_width, alpha_bar, samples, sense_step, noise, diagnostics=True):
    """Inputs: masked physical coil k-space [C,H,W], bool [H,W], float32 noise bank.
    Each denoiser call receives float32 [1,2,H,W] and a long training timestep [1].
    The denoiser can have FP or quantized weights. It must predict epsilon.
    """
    if alpha_bar.shape != (1000,) or not (0 < sense_step <= 1):
        raise ValueError("Expected the brain 1000-step schedule and 0 < SENSE step <= 1")
    if observed.ndim != 3 or mask.shape != observed.shape[-2:] or mask.device != observed.device:
        raise ValueError("Expected coil k-space and mask on the same grid and device")
    if noise.shape != draw_shape(samples, mask.shape) or noise.dtype not in (np.float32, torch.float32):
        raise ValueError("Incorrect float32 noise bank shape or dtype")
    sens, scale = measured_calibration(observed, mask, acs_width)
    y = observed / scale
    norm = torch.linalg.vector_norm(y)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid measured k-space norm")
    zf = adjoint(y, sens, mask)
    abar = alpha_bar.detach().double().cpu().tolist()
    if not (0 < abar[-1] and abar[0] < 1 and all(a > b for a, b in zip(abar, abar[1:]))):
        raise ValueError("Cumulative alpha must decrease within (0,1)")
    trace = []
    cursor = 0

    def next_noise():
        nonlocal cursor
        draw = torch.as_tensor(noise[cursor], device=y.device).unsqueeze(0)
        cursor += 1
        return draw

    def reverse(x, grid, stage, sample_index):
        for index in reversed(range(len(grid))):
            t = grid[index]
            a = abar[t]
            prev = abar[grid[index - 1]] if index else 1.
            beta = 1 - a / prev
            eps = denoiser(x, torch.tensor([t], device=y.device, dtype=torch.long))
            if eps.shape != x.shape or (diagnostics and not torch.isfinite(eps).all()):
                raise ValueError(f"Invalid epsilon in {stage} at t={t}")
            x0 = ((x - math.sqrt(1 - a) * eps) / math.sqrt(a)).clamp(-1, 1)
            # Exact respaced DDPM posterior mean with the component-clipped x0.
            mean = (math.sqrt(prev) * beta / (1 - a)) * x0 + (math.sqrt(a / prev) * (1 - prev) / (1 - a)) * x
            draw_id = cursor
            innovation = next_noise()
            stochastic = stage == "coarse" and index > 0
            proposal = mean + math.sqrt(beta) * innovation if stochastic else mean
            target = y
            if stochastic:
                target = math.sqrt(prev) * y + math.sqrt(1 - prev) * encode(complex_image(eps), sens, mask)
            image, before = dc_update(complex_image(proposal), target, sens, mask, sense_step)
            row = dict(stage=stage, sample=sample_index, t=t, draw=draw_id,
                       applied_noise_variance=beta if stochastic else 0.)
            if diagnostics:
                predicted = encode(image, sens, mask)
                row.update(target_pre_rel_y=float(before.norm() / norm),
                           target_post_rel_y=float((predicted - target).norm() / norm),
                           measured_rel_y=float((predicted - y).norm() / norm))
            trace.append(row)
            x = channels(image)
        return x

    coarse_grid = spaced_grid(len(abar), COARSE_STEPS)
    refine_grid = spaced_grid(len(abar), REFINE_GRID)[:REFINE_STEPS]
    coarse_sum = torch.zeros_like(channels(zf))
    for sample in range(samples):
        coarse_sum += reverse(next_noise(), coarse_grid, "coarse", sample)
    coarse = coarse_sum / samples
    refined = reverse(coarse, refine_grid, "refine", 0)
    if cursor != len(noise) or not torch.isfinite(refined).all():
        raise RuntimeError("Incomplete or nonfinite coarse/refine reconstruction")
    return Reconstruction(complex_image(coarse), complex_image(refined), zf, sens, scale, trace)
