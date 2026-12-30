# U-Net-GPTQ

**English** · [한국어](README.ko.md) · [Latest public report (Korean)](reports/UNet-GPTQ-model-experiment-report-261230-public.md)

How much precision can a diffusion U-Net give up while preserving brain MRI reconstruction quality? This project studies 4-bit GPTQ weights, per-call activation precision, and integer execution on undersampled multi-coil brain FLAIR MRI. It measures image quality, agreement with measured k-space, reconstruction time, and GPU memory.

**Results through 2026-12-30.** On 33 held-out exams, GPTQ W4 increased mean magnitude NMSE by **1.50%** relative to the floating-point model. In a separate validation study, none of the four integer policies met all six quality and memory requirements. The independent evaluation therefore covered the weight comparison only.

## Reconstruction protocol

A two-channel U-Net predicts noise from the real and imaginary components of a complex slice. Each reconstruction runs 100 coarse calls followed by 20 refinement calls. Data consistency (DC) uses the measured k-space after each reverse step.

| Setting | Study protocol |
| --- | --- |
| Input | Multi-coil brain FLAIR, 4× Cartesian undersampling, 24 central calibration lines |
| FP baseline | Standard model weights at 100,000 training steps |
| GPTQ W4 | Symmetric 4-bit weights, group size 64, 39 convolutional and 16 linear layers |
| Calibration | Three training exams, one slice per exam |
| Paired comparison | Same observation, mask, noise, sampling schedule, and SENSE step size of 0.8 |
| Evaluation | Final output after DC, equal exam weights, 10,000 paired bootstrap resamples by exam |

Each path feeds its own output into the next call. The quality comparison uses a fully sampled reference. Zero filling (ZF) provides a baseline by setting unmeasured k-space entries to zero.

## Independent evaluation

The frozen comparison used one prespecified slice per exam. Both models ran in FP32. The W4 path dequantized its weights and applied no additional activation quantization. All 33 pairs passed the replay checks.

| Global metric | ZF | FP | GPTQ W4 | W4 − FP [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Magnitude NMSE ↓ | 0.04002348 | 0.03833221 | 0.03890826 | +0.00057605 [+0.00041960, +0.00076312] |
| SSIM ↑ | 0.76392641 | 0.72843173 | 0.72583974 | −0.00259199 [−0.00278098, −0.00239850] |
| Relative residual on measured k-space ↓ | 0.18707402 | 0.17133611 | 0.17129982 | −0.00003629 [−0.00004508, −0.00002914] |

**Magnitude normalized mean squared error (NMSE) was the primary endpoint.** W4 reduced the measured residual while increasing image NMSE in every pair. The NMSE interval was wider than the prespecified precision target. The study did not establish equivalence. No overlapping exam keys or source files were found. Patient-level independence could not be verified.

A post-hoc analysis found that FP reduced NMSE relative to ZF in 23 exams. SSIM also fell in 13 of those 23 exams. All 23 retained an NMSE at or below the ZF baseline under W4. This whole-slice comparison cannot establish lesion preservation. [Independent evaluation and post-hoc analysis](reports/UNet-GPTQ-model-experiment-report-261230-public.md)

## Activation precision and integer execution

An **A8 budget** counts how many of the 120 U-Net calls use 8-bit inputs at the 55 target layers. Mixed policies use A4 for the remaining calls. S0 uses layerwise absolute maxima throughout. S2 uses log-SNR bins with MSE-based scale selection during coarse sampling and layerwise absolute maxima during refinement.

### Validation and policy selection

Quality evaluation used 15 exams, one prespecified slice per exam for global scores, and 340 annotated regions of interest (ROIs) across 131 slices for local scores. A separate four-slice benchmark measured time and peak GPU allocation in isolated processes.

| Integer policy | A8 calls, coarse + refine | Criteria met | Mean s/slice | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| S0 AllA8 | 100 + 20 | 5/6 | 8.6334 | 710.838 |
| S2 AllA8 | 100 + 20 | 5/6 | 8.6534 | 710.838 |
| S2 C0F12 | 0 + 12 | 1/6 | 9.4304 | 707.150 |
| S2 Sigma8 | 2 + 10 | 1/6 | 9.4345 | 710.838 |

Selection required passing limits on global and ROI NMSE, global and ROI SSIM, the exam-average additional ROI failure rate, and peak allocated memory. An additional failure occurred when W4 met the ZF baseline for ROI NMSE and the integer policy exceeded it. S0 AllA8 exceeded the failure limit. S2 AllA8 had zero additional failures among 146 eligible ROIs but exceeded the global SSIM loss limit. The selection rule ranks candidates by runtime only after they pass all six limits. [Selection criteria and timing](reports/UNet-GPTQ-model-experiment-report-261229-public.md)

### What changed between simulation and integer execution?

On the same 15 validation exams, S2 AllA8 simulation rounded and dequantized activations before FP32 computation. The integer path used the same precision schedule and frozen scales. Mean complex relative L2 between their final outputs was **0.01308749**. Magnitude accounted for **49.14%** and phase for **50.86%** of the squared difference. These are equal-weight averages of per-exam shares.

The mean reference-based SSIM difference (simulation minus integer) was +0.000008946, with a 95% interval of [−0.000074653, +0.000107739]. Magnitude SSIM is insensitive to phase, and signed differences can cancel across exams. [Magnitude and phase analysis](reports/UNet-GPTQ-model-experiment-report-261230-public.md)

### Weight storage and runtime

In a separate BF16-activation benchmark, switching from W4 weights cached in BF16 to packed INT4 reduced mean peak allocation from **1,629.71 to 1,033.17 MiB** but increased mean runtime from **6.547 to 20.116 s/slice**. These measurements cover the full reconstruction after setup. PyTorch peak allocation excludes some GPU memory use. The BF16 and integer-activation benchmarks used different execution paths and should be interpreted separately. [Memory benchmark](reports/UNet-GPTQ-model-experiment-report-261218-public.md)

## Getting started

Use Python 3.10 or later in a virtual environment. From the repository root, install the test dependencies and run the synthetic data and metric checks.

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests/test_data_pipeline.py tests/test_metric_definitions.py
```

These checks use synthetic fixtures and run on CPU without MRI data or checkpoints. Reproducing the full experiments requires authorized data, a compatible training environment, matching checkpoints, and frozen calibration and replay inputs. Integer benchmarks also require compatible GPU kernels. Keep research data and generated artifacts outside version control.

| Task | Code |
| --- | --- |
| Data handling and annotations | [fastMRI inputs](src/unet_gptq/datas/fastmri_dataset.py) · [fastMRI+ regions](src/unet_gptq/datas/fastmri_plus.py) |
| Reconstruction | [Coarse and refine sampler](src/unet_gptq/diffusion/brain_coarse_refine.py) · [FP evaluation](src/unet_gptq/train/brain_fp.py) |
| Quantization | [W4 calibration](src/unet_gptq/train/brain_w4.py) · [Activation quantization](src/unet_gptq/quantization/activation.py) |
| Evaluation | [ROI metrics](src/unet_gptq/evaluation/roi_eval.py) · [Sensitivity](src/unet_gptq/evaluation/m4_sensitivity.py) · [Integer execution](src/unet_gptq/evaluation/m4s/integer_s2.py) |

## Research roadmap

The next question is whether matching the state after DC can preserve global and ROI quality over the full trajectory at a fixed precision budget.

| Planned stages | Research question |
| --- | --- |
| R1–R2 | How do activation quantization and integer implementation affect the same input before and after DC? |
| R3–R5 | How do bias and gain correction, transition reconstruction, and a DC-aware objective compare? |
| R6–R7 | Do gains persist over 120 calls at an acceptable runtime and memory cost, and do they generalize to new exams? |

Keep the existing weights and S2 scales fixed. Fit new correction parameters on separate calibration data. Reserve a new independent cohort for the final assessment of future methods.

## Public research reports

The reports are written in Korean. They contain aggregate findings and experimental limitations.

- [2026-12-30 · Independent evaluation, SSIM, and complex error decomposition](reports/UNet-GPTQ-model-experiment-report-261230-public.md)
- [2026-12-29 · Policy selection, GPU benchmarks, and SSIM attribution](reports/UNet-GPTQ-model-experiment-report-261229-public.md)
- [2026-12-28 · Scale and bit-width comparison with integer kernels](reports/UNet-GPTQ-model-experiment-report-261228-public.md)
- [2026-12-26 · Activation sensitivity and precision allocation](reports/UNet-GPTQ-model-experiment-report-261226-public.md)
- [2026-12-18 · ROI evaluation, memory use, and activation profiling](reports/UNet-GPTQ-model-experiment-report-261218-public.md)

## License and Attribution

Copyright © 2026 Jiin Jeon. All rights reserved.

The original source code, experimental implementations,
and research reports in this repository are protected
by copyright. No open-source license has been granted
for these original contributions.

For reuse beyond applicable legal exceptions and
GitHub's Terms of Service, please contact the author.

### Third-party software

Third-party components remain subject to their
respective licenses and copyright notices.

- [DiffuseRecon](https://github.com/cpeng93/DiffuseRecon) — MIT
- [GPTQ](https://github.com/IST-DASLab/gptq) — Apache-2.0
- [fastMRI](https://github.com/facebookresearch/fastMRI) — MIT
- [fastMRI+](https://github.com/microsoft/fastmri-plus) — MIT

### Data and model checkpoints

The fastMRI dataset is governed by the
[NYU fastMRI Data Sharing Agreement](https://fastmri.med.nyu.edu/).

Dataset access must be obtained through the official
distribution channels.

No rights to redistribute datasets, derived data files,
or model checkpoints are granted by this repository.

### Research disclaimer

This project is intended for experimental research
and has not been validated for clinical or diagnostic use.
