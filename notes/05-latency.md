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

_To be filled in._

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
| SmolVLA, all demos, 20k, seed 2000 | 39% (0.89) | 7% (0.58) | 1% (0.33) |
| SmolVLA, all demos, 20k, seed 3000 | 45% (0.83) | 19% (0.59) | 0% (0.31) |
| Diffusion Policy, all demos, 80k, seed 1000 | 52% (0.91) | 14% (0.82) | 54% (0.93) |

Success rate, average maximum coverage in brackets.

- **Darker images hurt both** about equally (SmolVLA 42% → 13% on average, DP 52% → 14%).
- **Pixel noise breaks SmolVLA (0–1%) and doesn't affect Diffusion Policy (54%).** Pretraining does not
  imply robustness here.
- Hypotheses (not tested yet): SmolVLA's vision encoder is frozen, pretrained on clean natural images and
  never adapted to PushT; the 96×96 image is upscaled to its much larger input, so pixel noise becomes
  large blotches. Diffusion Policy's ResNet-18 is trained on PushT itself with random-crop augmentation,
  and its downsampling averages out pixel noise.
- Caveats: one DP seed, two SmolVLA seeds, one strength per perturbation.
