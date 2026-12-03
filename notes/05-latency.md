# Step 5: inference latency (edge-style) and robustness

**Reading:** nothing new. Background: SmolVLA paper section 4.7 (asynchronous inference), already read.

## Concept

PushT runs at 10 Hz: a new action every 100 ms. Both policies predict a chunk of actions and execute 8
before predicting again, so one chunk must take < 8 × 100 ms = **800 ms**, or the robot waits (unless
inference runs in parallel with execution: asynchronous inference, SmolVLA section 4.7).

Cost of one chunk:
- **Diffusion Policy:** ResNet-18 on the image once, then a 1D temporal U-Net (over the 16×2 action
  sequence, conditioned on image features via FiLM) for **100 denoising passes**.
- **SmolVLA:** the VLM on [image, text, state] once (KV cache), then the ~100M action expert for **10
  flow-matching passes**.

## Decisions

- **Report:** latency per chunk (median, 95th percentile) and per executed action (chunk / 8); whether a
  chunk fits the 800 ms budget; FLOPs per chunk (hardware-independent, so readers can extrapolate to their
  own robot computer). We can't truly emulate a robot computer (a Jetson-class GPU is ~10× weaker than the
  laptop GPU, and its CPU cores are ARM), so we report cost and measured latency on reference hardware.
- **Precision:** fp32 (as evaluated) and bf16 on the GPU; check that bf16 doesn't change success.
- **CPU:** limited to 4 threads, as an edge-like budget.
- **Protocol:** batch size 1, warm-up runs before timing, `torch.cuda.synchronize()` around GPU timings,
  many repetitions; the policies' own chunk functions, not the action queue.

## Results: latency

`scripts/latency.py`, batch size 1, one real frame, laptop on AC power (a first run on battery was 40% slower
for Diffusion Policy: the GPU is power-capped on battery). Median of 50 (GPU) / 10 (CPU) chunks after warm-up;
raw numbers in `results/latency.json`.

| Policy | Success | GPU fp32 | GPU bf16 | CPU, 4 threads | GFLOPs/chunk | Fits 800 ms? |
|---|---|---|---|---|---|---|
| Diffusion Policy, DDPM 100 steps (default) | 63% | 2,030 ms | 1,581 ms | 5,335 ms | 235 | no |
| Diffusion Policy, DDIM 20 steps | 60% | 410 ms | 326 ms | 1,034 ms | 48 | GPU only |
| **Diffusion Policy, DDIM 10 steps** | **61%** | **208 ms** | 176 ms | **560 ms** | 25 | **GPU and CPU** |
| SmolVLA, 10 flow steps | 42% ± 3 | 718 ms | 670 ms | 5,934 ms | 358 | GPU only |

Diffusion Policy rows: the pretrained `lerobot/diffusion_pusht` (263M parameters); SmolVLA 450M. All rows from
one run; between runs SmolVLA varied by ~15% (625 ms in an earlier run).

**Fewer sampling steps for Diffusion Policy** (pretrained model, 100 episodes; only the sampler changes, no
retraining):

| Sampler | Success | Coverage |
|---|---|---|
| DDPM, 100 steps (default) | 63% [53–72] | 0.93 |
| DDPM, 50 steps | 62% [52–71] | 0.95 |
| DDIM, 50 steps | 68% [58–76] | 0.94 |
| DDIM, 20 steps | 60% [50–69] | 0.96 |
| DDIM, 10 steps | 61% [51–70] | 0.96 |

- **DDIM with 10 steps keeps the success rate (61% vs. 63%, within noise) at 10× less compute.** DDIM is a
  deterministic sampler designed for large steps; same trained network.
- **With it, Diffusion Policy is the fastest policy:** ~3.5× faster than SmolVLA on the GPU and ~10×
  on the CPU, and the only one meeting the 10 Hz budget on a 4-thread CPU.
- **SmolVLA's speed advantage in the first comparison came from Diffusion Policy's default sampler
  (100 DDPM steps), not from the method.** A fair latency comparison has to tune the inference settings
  of both, as for SmolVLA's flow steps (5 steps were also free).
- bf16 helps little for either.

**Why FLOPs don't predict latency** (torch profiler, one chunk on the GPU, default samplers):

| Policy | GPU kernels per chunk | GPU busy | Wall time |
|---|---|---|---|
| Diffusion Policy | 37,062 | 2,005 ms | 2,089 ms |
| SmolVLA | 13,928 | 71 ms | 547 ms |

- **SmolVLA is launch-bound:** the GPU computes for 13% of the time; the rest is the CPU launching ~14k
  small kernels one by one (Python and launch overhead, higher under WSL2).
- **Diffusion Policy keeps the GPU busy, but 54% of GPU time is cuDNN memory-layout conversion**
  (`nchwToNhwc`, 5,234 calls) and only 40% the convolutions themselves. `cudnn.benchmark` doesn't help
  (2,245 ms vs. 2,086 ms); disabling TF32 gains 8% (1,919 ms). Removing the conversions needs a compiled or
  exported deployment (torch.compile, ONNX/TensorRT): next step, outside v1.
- Lesson: at batch size 1, measure; parameter counts and FLOPs mislead.

## Flow-matching steps (SmolVLA, all demos, 20k, seed 1000)

| Flow steps at inference | Success | Coverage |
|---|---|---|
| 10 (default) | 43% [34–53] | 0.90 |
| 5 | 43% [34–53] | 0.86 |
| 2 | 28% [20–38] | 0.85 |

Only the ODE integration changes (no retraining). 5 steps are free: the learned paths are close to straight.
At 2 steps the Euler steps are too coarse and chunks drift off.

## Step 5b: robustness to visual perturbations

`scripts/eval_perturbed.py` perturbs every rendered observation (`PushTEnv._render`) at evaluation time;
nothing like it was seen in training. Same 100 start positions as all other evaluations.
- **dark:** brightness × 0.6 (dimmer lighting)
- **noise:** additive Gaussian pixel noise, σ = 25 of 255 (camera noise)

| Model | Clean | Dark | Noise |
|---|---|---|---|
| SmolVLA, default (action expert only), seeds 1000 / 2000 / 3000 | 43 / 39 / 45% | 11 / 7 / 19% | 2 / 1 / 0% |
| SmolVLA, VLM unfrozen, vision encoder frozen (seed 1000) | 38% (0.75) | 21% (0.53) | 0% (0.23) |
| SmolVLA, vision encoder unfrozen only, seeds 1000 / 2000 / 3000 | **70 / 73 / 65%** | 49 / 55 / 57% | 63 / 69 / 52% |
| SmolVLA, vision encoder and VLM unfrozen, seeds 1000 / 2000 / 3000 | **69 / 67 / 58%** | 54 / 57 / 50% | 54 / 61 / 55% |
| Diffusion Policy, 80k steps, seeds 1000 / 2000 / 3000 | 52 / 51 / 68% | 14 / 14 / 2% | 54 / 43 / 51% |
| Diffusion Policy, pretrained | 63% (0.93) | 13% (0.80) | 60% (0.96) |

Success rate, average maximum coverage in brackets; 100 episodes each, all demos, 20k steps for SmolVLA.

- **Default SmolVLA collapses under pixel noise (0–2%, 3 seeds); Diffusion Policy is barely affected**
  (49% ± 6 over 3 seeds, 60% for the pretrained model). **Darker images hurt both** (~10–13%).
- **The frozen vision encoder is the cause.** Unfreezing everything (393M trainable parameters instead of
  ~100M) gives the best results in the study: 65% ± 6 clean, 54% dark, 57% noisy (3 seeds; +22 points
  [+10, +34] over the default, significant after correction). Unfreezing only the vision encoder (186M
  trainable, 14.8 GiB peak GPU memory at batch 32, `scripts/train_smolvla_visionft.py`) gives the same or
  better: 69% ± 4 clean, 54% ± 4 dark, 61% ± 9 noisy (3 seeds). Unfreezing only the
  language/fusion layers (306M trainable, vision encoder frozen) changes nothing (38%, 21%, 0%). So the
  87M-parameter vision encoder, pretrained on natural images, doesn't transfer to PushT's 96×96 synthetic
  images until it is adapted; once adapted, it is also robust.
- Cost: full fine-tuning was ~2× slower per step than the default on a 48 GB NVIDIA GPU and needs more memory
  than the 8 GB laptop GPU (AdamW keeps two extra copies of every trainable weight).
- Caveats: one seed for the partial-unfreezing variants; one strength per perturbation. Vision-only
  fine-tuning at batch 32 does not fit the 8 GB laptop GPU (spills into system memory, ~100× slower).

## Equal training cost (48 GB GPU, 3 seeds each)

Per-step cost measured alone on the same GPU, batch 32: Diffusion Policy 0.072 s, SmolVLA frozen 0.277 s (3.8×),
vision encoder unfrozen 0.481 s (6.7×), everything unfrozen 0.509 s (7.1×); memory 4.9 / 5.4 / 14.8 / 16.4 GB.
The frozen ratio matches the laptop (0.21 vs. 0.80 s = 3.8×), so costs are given in Diffusion-Policy-step
equivalents.

| Policy | ≈70k equivalents | ≈140k equivalents |
|---|---|---|
| Diffusion Policy (140k-step schedule) | 39% ± 2 (70k) | 59% ± 8 (140k) |
| SmolVLA frozen (40k-step schedule; 20k-step run for 70k) | 41% ± 4 (20k) | 45% ± 6 (40k) |
| SmolVLA vision encoder unfrozen | **54% ± 2** (10k) | **69% ± 4** (20k) |
| SmolVLA everything unfrozen | 57% ± 6 (10k) | 65% ± 6 (20k) |

- Same ordering at both budgets: adapted SmolVLA ≥ Diffusion Policy ≥ frozen SmolVLA. The gaps at ~140k are not
  significant with 3 seeds (vision-only vs. DP +10 [−2, +22]; DP vs. frozen +14 [0, +28]; Holm p = 0.22, 0.14).
- Frozen SmolVLA plateaus (41% / 54% / 45% at 20k / 30k / 40k steps); Diffusion Policy keeps improving.
- Vision-only SmolVLA with less data: 103 demos 49% (34% at 10k), 21 demos 2% (1 seed each).
- Two of the frozen 40k runs crashed at start (out of memory, too many jobs on one GPU) and were restarted.
