"""How do SmolVLA's frozen image features change with image resolution? (ALOHA transfer cube, no simulator)

Why: frozen SmolVLA succeeds more often with 72x96 images than with 480x640 ones, at the same training loss. This
script looks at the frozen encoder (SigLIP + connector of lerobot/smolvla_base; unchanged by our fine-tuning,
train_expert_only=True) on dataset frames, at both resolutions, with the same preprocessing as the policy.

Measures, per resolution (all distances are 1 - cosine similarity of the flattened 64 image tokens):
  1. Sensitivity: how much the features move under nuisance changes of the 480x640 frame (4 px shift, pixel noise
     sigma 0.02) compared with a real scene change (the frame 0.1 s later) and with an unrelated frame (another
     episode). A low nuisance/real ratio means the features follow the scene, not the pixels.
  2. Linear probe: ridge regression from the features to the robot state (14 joint positions) and to the
     demonstrated action, cross-validated by episode (5 outer folds, alpha chosen by inner folds). Held-out R^2
     says how much task-relevant information is linearly readable, and whether it generalises to new episodes.

Usage: python scripts/encoder_features_aloha.py [--policy PATH] [--every 10] [--out results/encoder_features_aloha.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

LOW_RES = (72, 96)  # as scripts/lowres_patch.py
BLUR_SIGMA = 2.5  # px at 480x640: half-power at the Nyquist frequency of 72x96 (downsampling factor ~6.7)
KEYS = {"full": "full_res_480x640", "low": "low_res_72x96", "blur": "blur_sigma2.5_480x640"}
GAP = 5  # frames between "real change" pairs: 0.1 s at 50 Hz
ALPHAS = [10.0 ** k for k in range(-7, 3)]  # features are unit-normalised, so small alphas


def gaussian_blur(img, sigma=BLUR_SIGMA):
    """Separable Gaussian blur of [B, C, H, W], reflect padding; keeps the 480x640 pixel grid."""
    r = int(4 * sigma)
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-x**2 / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(img.shape[1], 1, 1, 1)
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k, groups=img.shape[1])
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=img.shape[1])


def preprocess(img, low_res):
    """img: [B, 3, 480, 640] in [0, 1] -> SigLIP input, exactly as SmolVLA's prepare_images (plus the low-res patch)."""
    mode = {True: "low", False: "full"}.get(low_res, low_res)  # bool kept for codec_features_aloha.py
    if mode == "low":
        img = F.interpolate(img, size=LOW_RES, mode="area")
    elif mode == "blur":
        img = gaussian_blur(img)
    img = resize_with_pad(img, 512, 512, pad_value=0)
    return img * 2.0 - 1.0


def shift(img, px=4):  # translate right by px, replicating the left edge (no wrap-around)
    return torch.cat([img[..., :, :1].expand(-1, -1, -1, px), img[..., :, :-px]], dim=-1)


def noise(img, sigma=0.02, seed=0):
    g = torch.Generator(device=img.device).manual_seed(seed)
    return (img + sigma * torch.randn(img.shape, generator=g, device=img.device)).clamp(0, 1)


def cos_dist(a, b):
    return (1 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)).cpu().numpy()


def r2(y, pred):
    keep = y.var(0) > 1e-8
    return float(np.mean(1 - ((y - pred) ** 2).sum(0)[keep] / ((y - y.mean(0)) ** 2).sum(0)[keep]))


def ridge_predict(K_tr, K_te, y_tr, alpha):
    """Kernel (dual) ridge with a linear kernel on centred features: fast when features >> samples."""
    n = K_tr.shape[0]
    H = np.eye(n) - 1.0 / n
    Kc = H @ K_tr @ H
    Kte_c = (K_te - K_te.mean(1, keepdims=True) - K_tr.mean(0, keepdims=True) + K_tr.mean()) @ H
    coef = np.linalg.solve(Kc + alpha * np.eye(n), y_tr - y_tr.mean(0))
    return Kte_c @ coef + y_tr.mean(0)


def probe(X, y, episodes, n_folds=5):
    """Nested episode-wise cross-validation; returns mean held-out R^2 and the chosen alphas."""
    K = X @ X.T
    uniq = np.unique(episodes)
    folds = np.array_split(uniq, n_folds)
    scores, chosen = [], []
    for test_eps in folds:
        te = np.isin(episodes, test_eps)
        tr = ~te
        inner = np.array_split(np.unique(episodes[tr]), n_folds - 1)
        best = None
        for a in ALPHAS:
            s = []
            for val_eps in inner:
                va = np.isin(episodes, val_eps)
                fit = tr & ~va
                s.append(r2(y[va], ridge_predict(K[np.ix_(fit, fit)], K[np.ix_(va, fit)], y[fit], a)))
            if best is None or np.mean(s) > best[0]:
                best = (np.mean(s), a)
        chosen.append(best[1])
        scores.append(r2(y[te], ridge_predict(K[np.ix_(tr, tr)], K[np.ix_(te, tr)], y[tr], best[1])))
    return float(np.mean(scores)), float(np.std(scores)), chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="outputs/train/aloha_frozen_s1000/checkpoints/020000/pretrained_model")
    p.add_argument("--every", type=int, default=10, help="use every n-th frame of each episode as an anchor")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", default="results/encoder_features_aloha.json")
    p.add_argument("--modes", default="full,low", help="comma-separated: full, low, blur")
    args = p.parse_args()

    torch.manual_seed(0)
    policy = SmolVLAPolicy.from_pretrained(args.policy).to("cuda").eval()
    vlm = policy.model.vlm_with_expert

    ds = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human")
    cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"])
    ep = np.array(cols["episode_index"])
    fr = np.array(cols["frame_index"])
    ep_len = {e: (ep == e).sum() for e in np.unique(ep)}
    anchors = [i for i in range(len(ep)) if fr[i] % args.every == 0 and fr[i] + GAP < ep_len[ep[i]]]
    rng = np.random.default_rng(0)
    # "unrelated" partner: a random frame from another episode
    others = [int(rng.choice(np.flatnonzero(ep != ep[i]))) for i in anchors]
    print(f"{len(anchors)} anchor frames from {len(ep_len)} episodes", flush=True)

    def frames(idx):
        items = [ds[int(i)] for i in idx]
        img = torch.stack([it["observation.images.top"] for it in items]).to("cuda")
        return img, items

    @torch.no_grad()
    def embed(img, low_res):
        return vlm.embed_image(preprocess(img, low_res)).float()

    names = ["anchor", "shift", "noise", "later", "other"]
    modes = args.modes.split(",")
    feats = {lr: {n: [] for n in names} for lr in modes}
    dists = {lr: {n: [] for n in names[1:]} for lr in modes}
    states, actions = [], []
    for b in range(0, len(anchors), args.batch):
        idx = anchors[b : b + args.batch]
        img, items = frames(idx)
        later, _ = frames([i + GAP for i in idx])
        other, _ = frames(others[b : b + args.batch])
        states.append(torch.stack([it["observation.state"] for it in items]).numpy())
        actions.append(torch.stack([it["action"] for it in items]).numpy())
        variants = {"anchor": img, "shift": shift(img), "noise": noise(img, seed=b), "later": later, "other": other}
        for lr in modes:
            f = {n: embed(v, lr) for n, v in variants.items()}
            feats[lr]["anchor"].append(f["anchor"].flatten(1).cpu().numpy())
            for n in names[1:]:
                dists[lr][n].append(cos_dist(f["anchor"], f[n]))
        print(f"  {b + len(idx)}/{len(anchors)}", flush=True)

    y_state, y_action = np.concatenate(states), np.concatenate(actions)
    episodes = ep[anchors]
    result = {"n_anchors": len(anchors), "n_episodes": len(ep_len), "gap_frames": GAP, "policy": args.policy}
    for lr in modes:
        key = KEYS[lr]
        d = {n: np.concatenate(v) for n, v in dists[lr].items()}
        X = np.concatenate(feats[lr]["anchor"]).astype(np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)  # cosine geometry, as the distances
        res = {f"median_dist_{n}": float(np.median(v)) for n, v in d.items()}
        for n in ("shift", "noise"):
            res[f"ratio_{n}_to_later"] = float(np.median(d[n] / d["later"]))
        res["ratio_later_to_other"] = float(np.median(d["later"]) / np.median(d["other"]))
        for target, y in (("state", y_state), ("action", y_action)):
            m, s, chosen = probe(X, y, episodes)
            res[f"probe_r2_{target}"] = m
            res[f"probe_r2_{target}_sd_over_folds"] = s
            res[f"probe_alphas_{target}"] = chosen
        result[key] = res
        print(key, json.dumps(res, indent=2), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
