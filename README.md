# U-Net-GPTQ

This project measures how 4-bit GPTQ weight quantization changes brain FLAIR MRI reconstruction quality, agreement with measured k-space, and time per slice. The main study uses a two-channel U-Net trained on brain FLAIR and evaluates it with real multi-coil k-space.

## Brain FLAIR results · 30 November 2026

The primary FP checkpoint, `selected_fp.pt`, contains the **100,000-step model weights** from `latest_step_100000.pt`. The EMA from the same step had lower validation noise-prediction MSE (0.026164 versus 0.026317), but the model weights had lower magnitude and complex NMSE on all five slices in the 50-call DDIM comparison. Each FP file was verified by SHA-256 against its own W4 manifest. [Experiment report (Korean)](reports/UNet-GPTQ-model-experiment-report-261130.md)

### Reconstruction quality

Each volume contributed slice index 8. One volume was used for setup and the table averages the remaining **four validation slices**. Each FP/W4 pair used the same 4× mask, measured multi-coil data, and saved noise arrays (seed 1). The coarse/refine sampler used the 1,000-timestep training schedule, 100 coarse calls and 20 refine calls, with SENSE DC step size 0.8. Refinement started directly from the final coarse state after DC. W4 weights were dequantized for this FP32 quality comparison. [Sampler and reproduction guide](docs/brain-coarse-refine.md)

| Final reconstruction | Magnitude NMSE ↓ | Complex NMSE ↓ | Measured k-space relative residual ↓ |
|---|---:|---:|---:|
| Zero-filled baseline | 0.038707 | 0.051214 | 0.158935 |
| Model FP | 0.029625 | 0.050533 | 0.144992 |
| Model W4 | 0.029965 | 0.051037 | 0.144953 |
| EMA FP | 0.030707 | 0.052605 | 0.144749 |
| EMA W4 | 0.030674 | 0.052454 | 0.144782 |

Each W4 artifact was calibrated on three training slices using its own FP model. Both quantized the same 39 convolution and 16 linear weights, including the time embedding, residual-block time projections, and output convolution. The mean W4 minus FP change in magnitude NMSE was +0.000340 for the model weights and −0.000033 for the EMA weights. [Calibration and W4 generation](benchmarks/README.md)

### Whole-slice runtime and GEMM timing

On an RTX 5050 Laptop GPU, both execution paths used BF16 activations. One cached each W4 weight as BF16 for convolution or linear operations. The other prepacked the same W4 weights and used the packed INT4 kernel in all 55 layers. Time per slice includes all 120 U-Net calls, FFT and SENSE DC. It excludes one-time weight packing. Each entry averages four per-slice medians after warmup, with three timed reconstructions per slice.

| W4 source | Cached BF16 (s/slice) | Packed INT4 (s/slice) | Packed / BF16 | Relative L2 between final images |
|---|---:|---:|---:|---:|
| Model | 6.79 | 20.91 | 3.08× | 0.337% |
| EMA | 6.67 | 20.69 | 3.10× | 0.546% |

On one validation slice, `up_projections.2` had the largest cumulative convolution time difference for model W4 (+1,553.5 ms over 120 calls). The two GEMM comparisons below used the same BF16 patch tensor for each pair of operators. Both exclude patch preparation and weight setup.

| GEMM measurement at `up_projections.2` | BF16 `torch.mm` | Packed `_weight_int4pack_mm` |
|---|---:|---:|
| Patches from each of the 120 successive calls, cumulative GPU time averaged over two replays | 141.854 ms | 423.230 ms |
| One fixed patch matrix from the first refine call, median of 60 measurements per operator | 1.361 ms/call | 3.521 ms/call |

The fixed BF16 matrix had shape `[204800, 896]`. Its two GEMM outputs differed by a relative L2 of 3.98 × 10⁻⁵. Preparing that matrix took 11.072 ms once. In a separate full trajectory, patch preparation for the same layer averaged 10.275 ms per call. [Benchmark commands](benchmarks/README.md) · [Fixed-patch measurement code](benchmarks/real_patch_gemm.py)

## Earlier four-channel FP16 pilot · 23 November 2026

The pilot used adjacent slices 7 and 8 from one development fastMRI AXFLAIR volume. We synthesized single-coil k-space observations from the coil-combined complex images and applied a 4× undersampling mask. Both runs used the same knee-trained DiffuseRecon checkpoint, sampling seed 1, DC weight 0.5, 100 coarse steps and 20 refinement steps. With the phase check enabled, we applied a checkerboard phase to the images and shifted the mask and observed k-space to the corresponding coordinates.

| Mean over slices 7 and 8 | Phase check OFF | Phase check ON |
|---|---:|---:|
| Zero-filled magnitude NMSE ↓ | 0.03437 | 0.03437 |
| Coarse magnitude NMSE ↓ | 0.52007 | 0.08417 |
| Final magnitude NMSE ↓ | 0.29307 | 0.02374 |
| Final magnitude PSNR ↑ | 16.32 dB | 27.25 dB |
| Final relative L2 residual on measured k-space ↓ | 0.01615 | 0.00865 |

Changing the input representation reduced final magnitude NMSE by 91.9% on this slice pair. This measures the FP model's sensitivity to the input convention. The training domains, coil models and training methods used in Score-MRI and SSDiffRecon differ from this pilot, so their published scores cannot be compared directly with these values. [Pilot measurements](reports/UNet-GPTQ-model-experiment-report-261123.md) · [DiffuseRecon](https://arxiv.org/html/2203.04292v2#S3) · [Score-MRI](https://arxiv.org/abs/2110.05243) · [SSDiffRecon](https://arxiv.org/abs/2306.16654)

### Pilot implementation and verification

| Component | Current implementation or recorded check |
|---|---|
| Reconstruction | The pilot represents two adjacent complex slices as four real U-Net input channels. The sampler uses the saved observations and mask and applies the same DC weight during coarse sampling and refinement. [FP pilot](src/unet_gptq/train/inspect_utils.py) · [Sampler](src/unet_gptq/diffusion/samplers.py) |
| Weight quantization and paired inference | Conv2d GPTQ collects calibration statistics from input patches. The comparison runner loads the original FP weights and a saved W4 artifact into separate models and uses the same observations, mask and sampling seed for each condition. [Conv2d calibration](src/unet_gptq/quantization/conv_gptq.py) · [Artifact serialization](src/unet_gptq/quantization/gptq.py) · [Comparison runner](src/unet_gptq/train/run_exp.py) |
| Metrics | Five metrics recomputed from three FP runs matched their saved CSV values across 12 slice-stage rows. All 36 data pipeline and metric tests passed on 23 November 2026, including the PyTorch test comparing three evaluation paths. [Metric definitions](docs/metric_definitions.md) · [Verification results](reports/UNet-GPTQ-model-experiment-report-261123.md#v2-지표-정의와-검증-결과) |

### Pilot runner defaults

| CLI | Input | Model precision | Sampling seeds | Coarse / refine steps | DC weight |
|---|---|---|---|---|---|
| `inspect_utils` | HDF5 slice pair, generated mask | FP16 | `--seed 1` | 100 / 20 | `--dc-weight 0.5` |
| `run_exp` | Two saved slices and a mask | FP32 by default, `--use_fp16` for FP16 | `--seeds 0 1 2` | 100 / 20 | `--dc_weight 0.5` |

The Python function `run_pilot()` defaults to DC weight 1.0. Pass `dc_weight=0.5` when calling it directly to match the reported pilot. [Pilot arguments](src/unet_gptq/train/inspect_utils.py) · [Comparison runner arguments](src/unet_gptq/train/run_exp.py)

## Brain checkpoint selection and reproduction

The training cohort used exam-level splits (30 train, 33 validation, one development exam). The two-channel FP32 U-Net takes the real and imaginary components of one slice. For the reported experiment, both the FP baseline and the primary GPTQ calibration loaded the selected model weights. The same-step EMA supplied a separate FP/W4 pair. [Brain reconstruction guide](docs/brain-coarse-refine.md) · [Experiment settings and results](reports/UNet-GPTQ-model-experiment-report-261130.md)

Run the commands below in the training environment. Each candidate step preserves the full resumable `latest.pt` as `latest_step_XXXXXX.pt` in `paths.run_dir`. With `training.candidate_steps: null`, the trainer archives each validation step and the final step. The RunPod YAML in this checkout sets `train_steps: 10`. Set the intended training length before starting a new run. To keep specific steps, set a list such as `[20000, 50000, 100000]` before training. The EMA decay remains configurable under `training.ema_decay`.

```bash
cd stratch/brain_ddpm_scratch_v1
export BRAIN_DDPM_CONFIG="$PWD/configs/brain_ddpm_scratch_v1.runpod.yaml"
bash scripts/brain_ddpm.sh select_fp --mode both
```

The selector reloads each archived snapshot and prints both validation MSEs on one row per step. To evaluate only the current checkpoint, append `--checkpoint latest.pt`. To compare the model and EMA from the reported step, append `--checkpoint latest_step_100000.pt` in the environment containing that archive. To compare a subset, pass multiple archive filenames after `--checkpoint`. The printed `fp-comparison-*/` directory contains `comparison.json` and the lowest-MSE checkpoint of each kind (`model.pt`, `ema.pt`). Ties go to the earlier step. In `both` mode the FP decision stays pending.

To compare the two finalists with M2, set `comparison` to the absolute directory printed by the selector. The example reads the setup row from the local experiment protocol. Both calls use the same validation record, slice, mask, reconstruction seed, NFE and DC settings. With `--score-reference`, the NPZ metadata includes magnitude/complex NMSE and measured k-space residual for the reconstruction and its zero-filled baseline. Set `reconstruction.start_timestep` in YAML or pass `--start-timestep T` to initialize DDIM by forward-noising the normalized zero-filled adjoint at step T. Choose T between NFE − 1 and the last training timestep. Omitting both settings uses the original Gaussian initialization.

```bash
comparison=/absolute/path/to/fp-comparison-XXXXXX
setup_record=$(python -c 'import yaml; from pathlib import Path; print(yaml.safe_load(Path("../../configs/brain-coarse-refine.yaml").read_text())["setup_record"])')
for kind in model ema; do
  bash scripts/brain_ddpm.sh reconstruct --checkpoint "$comparison/$kind.pt" \
    --split val --record-index "${setup_record:?Missing setup_record in the local protocol}" --slice-index 8 --start-timestep 249 --score-reference --out "$comparison/m2-$kind.npz"
done
bash scripts/brain_ddpm.sh select_fp --mode model --from-comparison "$comparison"
```

Choose `--mode ema` to finalize the EMA winner. Either mode can also evaluate and finalize directly without `--from-comparison`. Finalization copies the evaluated bytes to `run_dir/selected_fp.pt` and records the step, weight kind, MSE, source snapshot hash and selected-file SHA-256 in `fp_selection.json`. An existing final selection is protected against replacement.

M2 FP reconstruction uses the verified selected file by default. For GPTQ calibration, load that file with `load_fp(selected_fp_path(run_dir), manifest, acs_width, device)`. Export calibrated layer results with `save_selected_w4(run_dir, results, output_dir, calibration=calibration)` from `brain_ddpm_scratch_v1.select_fp` with the project's `src` on `PYTHONPATH`. The existing exporter checks each calibrated source weight and writes the same FP file SHA-256 to the W4 manifest.

## Planned activation-precision and lesion evaluations

| Condition | Weights | Activation precision across 120 U-Net calls |
|---|---|---|
| B0 · Uniform A4 | Fixed W4 artifact | A4 at every targeted call |
| B1 · Selected A8 | Same artifact | A8 at preselected calls, A4 elsewhere |
| B2 · Random A8 control | Same artifact | A8 at randomly selected calls under the B1 budget, A4 elsewhere |

Freeze the activation calibration and call lists before evaluation. Pair the observations, masks, noise arrays, timesteps and DC settings across conditions. B0–B2 quality, latency and peak GPU memory remain open measurements. Independent test and lesion ROI evaluation are also pending. For paired longitudinal cases with reference segmentations, the planned endpoint is lesion-volume change error in mL. [Follow-up experiment design (Korean)](reports/UNet-GPTQ-model-experiment-report-261130.md)

Third-party code, data and checkpoints are subject to their respective distribution terms. [DiffuseRecon implementation](https://github.com/cpeng93/DiffuseRecon) · [GPTQ](https://github.com/IST-DASLab/gptq) · [fastMRI](https://github.com/facebookresearch/fastMRI) · [fastMRI+](https://github.com/microsoft/fastmri-plus)
