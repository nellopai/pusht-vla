# Step 5: inference latency (edge-style)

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

## Results

_To be filled in._
