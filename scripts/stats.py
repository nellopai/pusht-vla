"""Significance tests for the key comparisons, from the per-episode results in results/runs/.

Usage: python scripts/stats.py        -> results/stats.csv and a printed table

Every evaluation uses the same 100 start positions (environment seeds 1000-1099), so comparisons are paired.
  - Configurations with several training seeds: hierarchical paired bootstrap. Each replicate resamples the
    training seeds of each configuration (with replacement) and one shared set of 100 start positions (keeps
    the pairing), then takes the difference in mean success. 95% interval = 2.5/97.5 percentiles; the
    two-sided p-value is 2x the fraction of replicates on the other side of 0.
  - Single models on the same starts: exact McNemar test (binomial test on the discordant episodes).
  - Holm correction over the planned comparisons (fixed list below, decided before looking at the tests;
    8-9 were added with the equal-cost runs, before their results).
  - Second task (ALOHA transfer cube): its own family of comparisons with its own Holm correction, so the PushT
    results are unchanged. A1-A3 and A6 follow the experiment design (frozen vs. unfrozen as the main question,
    40 actions per chunk as the main setting); they were written down after the first seed's results and
    before the remaining seeds. A4-A5 (equal cost) were added before the 60k-step Diffusion Policy results, A7 (low resolution) before
    the low-resolution runs, A9 (noise augmentation) before the noise-augmented runs, A11 (blur) before the blurred runs.
  - ALOHA exploratory comparisons (A8, A10): no correction; holm column repeats the raw p-value.
  - PushT completion (P1-P4, added with the ACT and blur runs on PushT that fill the README's main table): its own
    family and Holm correction, so the earlier PushT and ALOHA results are unchanged. The comparisons are the table
    cells fixed when the runs were launched; the blur prediction (no change) was written into scripts/blur_patch.py
    before the runs. P5 (ACT, 8 vs 100 executed actions) is exploratory and uncorrected.
  - Follow-up (F1-F5, reviewer controls run after the grid was complete): ALOHA under test-time perturbations, a
    blur-strength sweep and ACT with a 16-action chunk on PushT. Own family and Holm correction; F1 (prediction: blur
    makes frozen SmolVLA more robust to pixel noise) was written into scripts/run_aloha_perturb.sh before the runs.
    F6-F8 are exploratory and uncorrected.
  - PushT exploratory (E1): vision-only vs fully unfrozen SmolVLA, reported in the paper's text; uncorrected.
  - ALOHA insertion (I1-I2, second ALOHA task): does blur help frozen SmolVLA beyond transfer cube? Own family and
    Holm correction. Decision rule fixed before the results (notes/06-aloha-insertion.md, commit 0214897): I1
    (success) is primary; I2 (mean highest task stage reached, 0-4; difference in stages, not percentage points)
    is always reported and decides only if success is below 10% in both conditions.
"""

import csv
import json
import zlib
from math import comb
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
N_BOOT = 10_000
rng = np.random.default_rng(0)


def successes(run):
    path = RUNS / f"{run}.json"
    return np.array(json.loads(path.read_text())["successes"], dtype=float) if path.exists() else None


def max_rewards(run):
    path = RUNS / f"{run}.json"
    return np.array(json.loads(path.read_text())["max_rewards"], dtype=float) if path.exists() else None


def group(runs, load=None):
    """Matrix seeds x episodes for the runs that exist (None if none exist)."""
    rows = [s for s in ((load or successes)(r) for r in runs) if s is not None]
    return np.stack(rows) if rows else None


def bootstrap(a, b):
    """Hierarchical paired bootstrap of mean(a) - mean(b); a, b: seeds x episodes on the same starts."""
    n_ep = a.shape[1]
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ep = rng.integers(0, n_ep, n_ep)
        sa = a[rng.integers(0, len(a), len(a))][:, ep]
        sb = b[rng.integers(0, len(b), len(b))][:, ep]
        diffs[i] = sa.mean() - sb.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return a.mean() - b.mean(), lo, hi, max(p, 1 / N_BOOT)


def mcnemar(a, b):
    """Exact McNemar test for two single runs on the same starts."""
    a_only, b_only = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    # Wald-style interval for the paired difference in proportions (for reporting only)
    d = (a_only - b_only) / len(a)
    se = np.sqrt(max(a_only + b_only - (a_only - b_only) ** 2 / len(a), 0)) / len(a)
    return d, d - 1.96 * se, d + 1.96 * se, p, f"{a_only} vs {b_only} discordant"


def seeds(prefix, suffix, seed_list=(1000, 2000, 3000, 4000, 5000)):
    return [f"{prefix}_s{s}_{suffix}" for s in seed_list]


SM, SMN = "020000_a8_n100", "020000_a8_perturb-noise_n100"
HELD = ["paraphrase", "heldout2", "heldout3", "heldout4"]
COMPARISONS = [  # name, A runs, B runs (A - B)
    ("1 equal steps: SmolVLA vs DP (20k, 206 demos)", seeds("smolvla_full", SM), seeds("dp_full", "020000_n100")),
    ("2 equal time: DP 80k vs SmolVLA 20k (206 demos)", seeds("dp_full80k", "080000_n100"), seeds("smolvla_full", SM)),
    ("3 data: SmolVLA vs DP (20k, 103 demos)", seeds("smolvla_subsetH", SM), seeds("dp_subsetH", "020000_n100")),
    ("4 fine-tuning: unfrozen vs default SmolVLA", seeds("smolvla_fullft", SM), seeds("smolvla_full", SM)),
    ("5 robustness (noise): DP 80k vs SmolVLA default",
     seeds("dp_full80k", "080000_perturb-noise_n100"), seeds("smolvla_full", SMN)),
    ("6 instructions: augmented vs single-sentence, held-out (seed 1000)",
     [f"smolvla_promptaug_s1000_020000_a8_task-{t}_n100" for t in HELD],
     [f"smolvla_full_s1000_020000_a8_task-{t}_n100" for t in HELD]),
    ("7 sampler: DP DDIM 10 vs DDPM 100 (pretrained)", ["dp_pretrained_ddim10_n100"], ["dp_pretrained_n100"]),
    # Equal training cost (DP-step equivalents, per-step costs measured alone on the same GPU): planned with the
    # equal-time runs, before their results. ~140k: DP 140k steps, frozen SmolVLA 40k (x3.8), vision-only 20k (x6.7).
    ("8 equal cost ~140k: vision-only SmolVLA 20k vs DP 140k",
     seeds("smolvla_visionft", SM), seeds("dp_full140k", "140000_n100")),
    ("9 equal cost ~140k: DP 140k vs frozen SmolVLA 40k",
     seeds("dp_full140k", "140000_n100"), seeds("smolvla_full40k", "040000_a8_n100")),
]


AL = "020000_a40_n100"
ALOHA_COMPARISONS = [  # name, A runs, B runs (A - B); seeds 1000-3000
    ("A1 ALOHA: SmolVLA vision encoder unfrozen vs frozen (20k)",
     seeds("aloha_visionft", AL, (1000, 2000, 3000)), seeds("aloha_frozen", AL, (1000, 2000, 3000))),
    ("A2 ALOHA: SmolVLA frozen (20k) vs ACT (100k)",
     seeds("aloha_frozen", AL, (1000, 2000, 3000)), seeds("aloha_act", "100000_n100", (1000, 2000, 3000))),
    ("A3 ALOHA equal steps: SmolVLA frozen vs DP (20k)",
     seeds("aloha_frozen", AL, (1000, 2000, 3000)), seeds("aloha_dp", "020000_n100", (1000, 2000, 3000))),
    ("A4 ALOHA equal cost: SmolVLA frozen 20k vs DP 40k (60k schedule)",
     seeds("aloha_frozen", AL, (1000, 2000, 3000)), seeds("aloha_dp60k", "040000_n100", (1000, 2000, 3000))),
    ("A5 ALOHA equal cost: SmolVLA unfrozen 20k vs DP 60k",
     seeds("aloha_visionft", AL, (1000, 2000, 3000)), seeds("aloha_dp60k", "060000_n100", (1000, 2000, 3000))),
    ("A6 ALOHA chunk: SmolVLA frozen, 40 vs 8 actions per chunk",
     seeds("aloha_frozen", AL, (1000, 2000, 3000)), seeds("aloha_frozen", "020000_a8_n100", (1000, 2000, 3000))),
    # Added before its results: images degraded to PushT's resolution (72x96) on the same task and demonstrations
    ("A7 ALOHA low resolution: SmolVLA vision encoder unfrozen vs frozen",
     seeds("aloha_visionftlr", AL, (1000, 2000, 3000)), seeds("aloha_frozenlr", AL, (1000, 2000, 3000))),
    # Added before its results (after inference-time and codec explanations were ruled out): does pixel-noise
    # augmentation at 480x640 give the low-res gain while keeping full resolution?
    ("A9 ALOHA noise augmentation: SmolVLA frozen 480x640, noise sigma 0.02 vs none",
     seeds("aloha_frozennoise", AL, (1000, 2000, 3000)), seeds("aloha_frozen", AL, (1000, 2000, 3000))),
    # Added before its results (after the blur feature analysis): does removing fine detail at 480x640, in training
    # and evaluation, give the low-resolution gain?
    ("A11 ALOHA blur: SmolVLA frozen 480x640, Gaussian blur sigma 2.5 px vs none",
     seeds("aloha_frozenblur", AL, (1000, 2000, 3000)), seeds("aloha_frozen", AL, (1000, 2000, 3000))),
]

PC = (1000, 2000, 3000)
PUSHT_COMPLETION = [  # name, A runs, B runs (A - B)
    ("P1 PushT equal steps: ACT vs DP (20k)", seeds("act_full", "020000_a8_n100", PC), seeds("dp_full", "020000_n100")),
    ("P2 PushT equal cost ~140k: DP 140k vs ACT 200k",
     seeds("dp_full140k", "140000_n100"), seeds("act_full", "200000_a8_n100", PC)),
    ("P3 PushT blur: SmolVLA frozen 20k, sigma 0.375 px vs none",
     seeds("smolvla_blur", SM, PC), seeds("smolvla_full", SM, PC)),
    ("P4 PushT blur: SmolVLA frozen 40k, sigma 0.375 px vs none",
     seeds("smolvla_blur40k", "040000_a8_n100", PC), seeds("smolvla_full40k", "040000_a8_n100", PC)),
]
PUSHT_COMPLETION_EXPLORATORY = [
    ("P5 PushT ACT 200k: 8 vs 100 executed actions (exploratory)",
     seeds("act_full", "200000_a8_n100", PC), seeds("act_full", "200000_a100_n100", PC)),
]

AN = "020000_a40_perturb-noise_n100"
FOLLOW_UP = [  # name, A runs, B runs (A - B)
    ("F1 ALOHA noise: SmolVLA frozen + blur vs frozen",
     seeds("aloha_frozenblur", AN, PC), seeds("aloha_frozen", AN, PC)),
    ("F2 ALOHA noise: SmolVLA vision encoder unfrozen vs frozen",
     seeds("aloha_visionft", AN, PC), seeds("aloha_frozen", AN, PC)),
    ("F3 ALOHA blur sweep: SmolVLA frozen, sigma 1.25 px vs none",
     seeds("aloha_frozenblur125", AL, PC), seeds("aloha_frozen", AL, PC)),
    ("F4 ALOHA blur sweep: SmolVLA frozen, sigma 5 px vs none",
     seeds("aloha_frozenblur500", AL, PC), seeds("aloha_frozen", AL, PC)),
    ("F5 PushT equal cost ~140k: DP 140k vs ACT chunk 16 200k",
     seeds("dp_full140k", "140000_n100"), seeds("act_chunk16", "200000_a8_n100", PC)),
]
AI = "020000_a40_n100"
INSERTION = [  # name, A runs, B runs (A - B)[, per-episode measure]
    ("I1 ALOHA insertion: SmolVLA frozen + blur vs frozen (success)",
     seeds("aloha_ins_frozenblur", AI, PC), seeds("aloha_ins_frozen", AI, PC)),
    ("I2 ALOHA insertion: SmolVLA frozen + blur vs frozen (highest stage, 0-4)",
     seeds("aloha_ins_frozenblur", AI, PC), seeds("aloha_ins_frozen", AI, PC), max_rewards),
]
PUSHT_EXPLORATORY = [
    ("E1 PushT: SmolVLA vision encoder unfrozen vs everything unfrozen, 3 seeds each (exploratory)",
     seeds("smolvla_visionft", SM, PC), seeds("smolvla_fullft", SM, PC)),
]
FOLLOW_UP_EXPLORATORY = [
    ("F6 PushT ACT 200k: chunk 16 vs chunk 100 (exploratory)",
     seeds("act_chunk16", "200000_a8_n100", PC), seeds("act_full", "200000_a8_n100", PC)),
    ("F7 ALOHA dark: SmolVLA frozen, dark vs clean (exploratory)",
     seeds("aloha_frozen", "020000_a40_perturb-dark_n100", PC), seeds("aloha_frozen", AL, PC)),
    ("F8 ALOHA noise: ACT, noise vs clean (exploratory)",
     seeds("aloha_act", "100000_perturb-noise_n100", PC), seeds("aloha_act", "100000_n100", PC)),
]

# Exploratory (reported without multiple-comparison correction, outside the Holm family): A8 was added after seeing
# that frozen SmolVLA scored higher at low than at full resolution; A10 tests one explanation of it (the dataset's
# video codec vs. the simulator's raw renders) on the unchanged 480x640 checkpoints.
ALOHA_EXPLORATORY = [
    ("A8 ALOHA resolution: SmolVLA frozen, 72x96 vs 480x640 images (exploratory)",
     seeds("aloha_frozenlr", AL, (1000, 2000, 3000)), seeds("aloha_frozen", AL, (1000, 2000, 3000))),
    ("A10 ALOHA codec: SmolVLA frozen 480x640, test images AV1 round-tripped vs raw (exploratory)",
     seeds("aloha_frozen", "020000_a40_testcodec_n100", (1000, 2000, 3000)),
     seeds("aloha_frozen", AL, (1000, 2000, 3000))),
]


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running


def main():
    rows = []
    for family, comparisons in (("PushT", COMPARISONS), ("ALOHA", ALOHA_COMPARISONS),
                                ("PushT completion", PUSHT_COMPLETION), ("Follow-up", FOLLOW_UP),
                                ("ALOHA insertion", INSERTION)):
        fam = run_family(comparisons, own_seed=family != "PushT")
        holm(fam)
        for r in fam:
            r["family"] = family
        rows += fam
    for r in run_family(ALOHA_EXPLORATORY, own_seed=True):
        r["family"] = "ALOHA exploratory (uncorrected)"
        r["p_holm"] = r["p"]
        rows.append(r)
    for fam_name, comps in (("PushT completion exploratory (uncorrected)", PUSHT_COMPLETION_EXPLORATORY),
                            ("Follow-up exploratory (uncorrected)", FOLLOW_UP_EXPLORATORY),
                            ("PushT exploratory (uncorrected)", PUSHT_EXPLORATORY)):
        for r in run_family(comps, own_seed=True):
            r["family"] = fam_name
            r["p_holm"] = r["p"]
            rows.append(r)
    for r in rows:
        r["p"], r["p_holm"] = f"{r['p']:.4f}", f"{r['p_holm']:.4f}"
    with open("results/stats.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['comparison']:66s} {r['diff_pct']:+6.1f} pts [{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}]  "
              f"p={r['p']} holm={r['p_holm']}  seeds {r['n_seeds_a']}v{r['n_seeds_b']}  {r['method']} {r['note']}")


def run_family(comparisons, own_seed=False):
    """own_seed: each comparison gets its own random stream, seeded from its name, so adding a comparison does not
    change the others (used for ALOHA; the PushT family keeps the shared stream its published numbers came from)."""
    global rng
    rows = []
    for name, ra, rb, *load in comparisons:
        if own_seed:
            rng = np.random.default_rng(zlib.crc32(name.split()[0].encode()))
        load = load[0] if load else None
        scale = 1 if load is max_rewards else 100  # stages stay in stages, success rates become percentage points
        a, b = group(ra, load), group(rb, load)
        if a is None or b is None:
            print(f"skip (missing runs): {name}")
            continue
        if name.startswith("6"):
            # 4 held-out sentences on the same model pair: concatenate episodes (400 paired episodes)
            d, lo, hi, p, note = mcnemar(a.reshape(-1), b.reshape(-1))
            method = "McNemar, 4 sentences x 100 starts"
            a, b = a[:1], b[:1]  # one trained model each (for the seed counts below)
        elif len(a) == 1 and len(b) == 1:
            d, lo, hi, p, note = mcnemar(a[0], b[0])
            method = "McNemar"
        else:
            d, lo, hi, p = bootstrap(a, b)
            method, note = "hierarchical paired bootstrap", ""
        rows.append({"comparison": name, "n_seeds_a": len(a), "n_seeds_b": len(b),
                     "diff_pct": round(scale * d, 2 if scale == 1 else 1), "ci95_low": round(scale * lo, 2 if scale == 1 else 1),
                     "ci95_high": round(scale * hi, 2 if scale == 1 else 1),
                     "p": p, "method": method, "note": note})
    return rows


if __name__ == "__main__":
    main()
