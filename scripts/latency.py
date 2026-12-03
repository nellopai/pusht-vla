"""Step 5: inference latency of one action chunk, Diffusion Policy vs. SmolVLA (batch size 1).

Usage: python scripts/latency.py            (writes results/latency.json and prints a table)

Measured per policy and setting (laptop GPU fp32, laptop GPU bf16, CPU with 4 threads):
  - latency of one chunk: policy.predict_action_chunk(batch), median and 95th percentile
  - per executed action: chunk / 8 (both policies execute 8 actions per chunk, as in the evaluations)
  - whether a chunk fits the real-time budget: 8 actions x 100 ms (PushT runs at 10 Hz) = 800 ms
  - FLOPs per chunk (torch's FlopCounterMode; hardware-independent) and parameter count
Input: one real frame of lerobot/pusht, through the policy's own preprocessor (normalisation, tokenisation).
Preprocessing is not timed: only the model computes one chunk.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from lerobot.datasets import LeRobotDataset
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

DP_PATH = "outputs/models/diffusion_pusht_migrated"
SMOLVLA_PATH = "outputs/train/smolvla_full_s1000/checkpoints/020000/pretrained_model"
TASK = "Push the T-shaped block onto the T-shaped target."
ACTIONS_PER_CHUNK = 8   # executed actions per chunk (n_action_steps in all evaluations)
BUDGET_MS = ACTIONS_PER_CHUNK * 100  # 10 Hz control
CPU_THREADS = 4         # edge-like CPU budget


def time_fn(fn, device: str, n_warmup: int, n_reps: int) -> list[float]:
    """Wall-clock durations (seconds) of n_reps calls to fn(), after n_warmup untimed calls.

    The warm-up absorbs one-off costs (CUDA context, memory allocation, cuDNN autotuning). CUDA kernels
    run asynchronously, so on the GPU each timed call is bracketed by synchronisation: earlier work must
    not leak into the measurement, and the clock stops only when this call's kernels have finished.
    """
    for _ in range(n_warmup):
        fn()

    durations = []
    for _ in range(n_reps):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    return durations


def load_frame():
    """One frame of lerobot/pusht as a batch of size 1 (image float in [0, 1], state, task)."""
    ds = LeRobotDataset("lerobot/pusht", episodes=[0])
    item = ds[50]
    return {
        "observation.image": item["observation.image"].unsqueeze(0),
        "observation.state": item["observation.state"].unsqueeze(0),
        "task": [TASK],
    }


def make_dp(frame, scheduler=None, steps=None):
    """Diffusion Policy; optionally another sampler, e.g. scheduler="DDIM", steps=10 (no retraining)."""
    config = DiffusionConfig.from_pretrained(DP_PATH)
    if scheduler:
        config.noise_scheduler_type, config.num_inference_steps = scheduler, steps
    policy = DiffusionPolicy.from_pretrained(DP_PATH, config=config)
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=DP_PATH)
    # DP looks at the last n_obs_steps (2) observations; use the same frame twice: shape (1, 2, ...)
    n = policy.config.n_obs_steps
    batch = {k: (v.unsqueeze(1).repeat_interleave(n, dim=1) if torch.is_tensor(v) else v) for k, v in frame.items()}
    return policy, pre(batch)


def make_smolvla(frame, steps=None):
    """SmolVLA; optionally fewer flow-matching integration steps (inference setting, no retraining)."""
    policy = SmolVLAPolicy.from_pretrained(SMOLVLA_PATH)
    if steps:
        policy.config.num_steps = steps
        policy.model.config.num_steps = steps
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=SMOLVLA_PATH)
    batch = dict(frame)
    batch["observation.images.camera1"] = batch.pop("observation.image")  # same rename as in training
    return policy, pre(batch)


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def measure(name, policy, batch, device, precision):
    policy = policy.to(device).eval()
    batch = to_device(batch, device)
    use_bf16 = precision == "bf16"

    def chunk():
        with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            if hasattr(policy, "reset"):
                policy.reset()  # empty action/observation queues: predict from this batch only
            return policy.predict_action_chunk(batch)

    n_warmup, n_reps = (5, 50) if device == "cuda" else (2, 10)
    times = time_fn(chunk, device, n_warmup, n_reps)
    ms = sorted(t * 1000 for t in times)
    median, p95 = statistics.median(ms), ms[min(len(ms) - 1, int(0.95 * len(ms)))]
    return {
        "policy": name, "device": device if device == "cuda" else f"cpu ({CPU_THREADS} threads)",
        "precision": precision, "chunk_ms_median": round(median, 1), "chunk_ms_p95": round(p95, 1),
        "per_action_ms": round(median / ACTIONS_PER_CHUNK, 1), "fits_800ms": median < BUDGET_MS,
        "n_reps": n_reps,
    }


def count_flops(policy, batch):
    policy = policy.to("cpu").eval()
    batch = to_device(batch, "cpu")
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        if hasattr(policy, "reset"):
            policy.reset()
        policy.predict_action_chunk(batch)
    return counter.get_total_flops()


def main():
    torch.set_num_threads(CPU_THREADS)
    frame = load_frame()
    rows, costs = [], {}
    policies = [
        ("Diffusion Policy", make_dp),
        ("Diffusion Policy, DDPM 50", lambda f: make_dp(f, "DDPM", 50)),
        ("Diffusion Policy, DDIM 50", lambda f: make_dp(f, "DDIM", 50)),
        ("Diffusion Policy, DDIM 20", lambda f: make_dp(f, "DDIM", 20)),
        ("Diffusion Policy, DDIM 10", lambda f: make_dp(f, "DDIM", 10)),
        ("SmolVLA", make_smolvla),
        ("SmolVLA, 5 flow steps", lambda f: make_smolvla(f, 5)),
        ("SmolVLA, 2 flow steps", lambda f: make_smolvla(f, 2)),
    ]
    for name, make in policies:
        policy, batch = make(frame)
        costs[name] = {
            "params_M": round(sum(p.numel() for p in policy.parameters()) / 1e6, 1),
            "gflops_per_chunk": round(count_flops(policy, batch) / 1e9, 1),
        }
        for device, precision in [("cuda", "fp32"), ("cuda", "bf16"), ("cpu", "fp32")]:
            rows.append(measure(name, policy, batch, device, precision))
            print(rows[-1])
        del policy
        torch.cuda.empty_cache()

    Path("results").mkdir(exist_ok=True)
    Path("results/latency.json").write_text(json.dumps({"costs": costs, "latency": rows}, indent=2))
    print(f"\n{'policy':26s} {'device':18s} {'prec':5s} {'chunk ms':>9s} {'p95':>7s} {'ms/action':>9s}  fits 800 ms")
    for r in rows:
        print(f"{r['policy']:26s} {r['device']:18s} {r['precision']:5s} {r['chunk_ms_median']:9.1f} "
              f"{r['chunk_ms_p95']:7.1f} {r['per_action_ms']:9.1f}  {r['fits_800ms']}")
    for name, c in costs.items():
        print(f"{name}: {c['params_M']} M parameters, {c['gflops_per_chunk']} GFLOPs per chunk")


if __name__ == "__main__":
    main()
