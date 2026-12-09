"""How far does the dataset's video codec move SmolVLA's frozen image features? (ALOHA transfer cube)

The policy is trained on AV1-decoded frames (the dataset videos) but sees raw renders in the simulator. Here we
render raw frames by replaying demonstration actions in the simulator, pass each through the dataset's codec
(scripts/codec_patch.py, LeRobot's default AV1 settings) and measure, at 480x640 and at 72x96:
  - feature distance raw vs. codec (the train/test gap), compared with
  - feature distance between a raw frame and the raw frame 0.1 s later (real motion), and
  - between frames of unrelated episodes,
all as 1 - cosine similarity of the flattened 64 image tokens of the frozen encoder, as encoder_features_aloha.py.

Usage: CODEC_PATCH_ACTIVE=0 python scripts/codec_features_aloha.py [--episodes 10] [--out results/codec_features_aloha.json]
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CODEC_PATCH_ACTIVE", "0")  # use the round-trip function only, do not patch the policy
os.environ.setdefault("MUJOCO_GL", "egl")

import gym_aloha  # noqa: F401,E402  (registers the environment)
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from codec_patch import STATS, av1_roundtrip  # noqa: E402
from encoder_features_aloha import GAP, cos_dist, preprocess  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="outputs/train/aloha_frozen_s1000/checkpoints/020000/pretrained_model")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--out", default="results/codec_features_aloha.json")
    args = p.parse_args()

    vlm = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval().model.vlm_with_expert
    ds = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human")
    ep_col = np.array(ds.hf_dataset.select_columns(["episode_index"])["episode_index"])
    actions = np.stack(ds.hf_dataset.select_columns(["action"])["action"])
    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels")

    raw, raw_later, coded, pix_diff = [], [], [], []
    for e in range(args.episodes):
        obs, _ = env.reset(seed=1000 + e)
        frames = [obs["top"]]
        for a in actions[ep_col == e][:-1]:
            obs, *_ = env.step(a)
            frames.append(obs["top"])
        for t in range(0, len(frames) - GAP, args.every):
            raw.append(frames[t])
            raw_later.append(frames[t + GAP])
            c = av1_roundtrip(frames[t])
            coded.append(c)
            pix_diff.append(np.abs(c.astype(np.int16) - frames[t]).mean())
        print(f"episode {e}: {len(frames)} frames rendered", flush=True)

    def to_t(xs):
        return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div(255).cuda()

    n = len(raw)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)  # "unrelated" partner: another anchor (mostly another episode)
    result = {"n_frames": n, "episodes": args.episodes, "gap_frames": GAP,
              "pixel_mean_abs_diff_raw_vs_codec_0_255": float(np.mean(pix_diff)),
              "codec_bytes_per_frame": STATS["bytes"] / max(STATS["frames"], 1)}
    for lr in (False, True):
        d = {"codec": [], "later": [], "other": []}
        for b in range(0, n, 32):
            sl = slice(b, b + 32)
            with torch.no_grad():
                f = {k: vlm.embed_image(preprocess(to_t(v[sl]), lr)).float()
                     for k, v in (("raw", raw), ("coded", coded), ("later", raw_later))}
                f_other = vlm.embed_image(preprocess(to_t([raw[i] for i in perm[sl]]), lr)).float()
            d["codec"].append(cos_dist(f["raw"], f["coded"]))
            d["later"].append(cos_dist(f["raw"], f["later"]))
            d["other"].append(cos_dist(f["raw"], f_other))
        d = {k: np.concatenate(v) for k, v in d.items()}
        key = "low_res_72x96" if lr else "full_res_480x640"
        result[key] = {f"median_dist_{k}": float(np.median(v)) for k, v in d.items()}
        result[key]["ratio_codec_to_later"] = float(np.median(d["codec"] / d["later"]))
        result[key]["frac_codec_larger_than_later"] = float(np.mean(d["codec"] > d["later"]))
        print(key, json.dumps(result[key], indent=2), flush=True)

    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}), f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
