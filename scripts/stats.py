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
"""

import csv
import json
from math import comb
from pathlib import Path

import numpy as np

RUNS = Path("results/runs")
N_BOOT = 10_000
rng = np.random.default_rng(0)


def successes(run):
    path = RUNS / f"{run}.json"
    return np.array(json.loads(path.read_text())["successes"], dtype=float) if path.exists() else None


def group(runs):
    """Matrix seeds x episodes for the runs that exist (None if none exist)."""
    rows = [s for s in (successes(r) for r in runs) if s is not None]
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


def main():
    rows = []
    for name, ra, rb in COMPARISONS:
        a, b = group(ra), group(rb)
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
                     "diff_pct": round(100 * d, 1), "ci95_low": round(100 * lo, 1), "ci95_high": round(100 * hi, 1),
                     "p": p, "method": method, "note": note})
    # Holm correction
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = running
    for r in rows:
        r["p"], r["p_holm"] = f"{r['p']:.4f}", f"{r['p_holm']:.4f}"
    with open("results/stats.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['comparison']:66s} {r['diff_pct']:+6.1f} pts [{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}]  "
              f"p={r['p']} holm={r['p_holm']}  seeds {r['n_seeds_a']}v{r['n_seeds_b']}  {r['method']} {r['note']}")


if __name__ == "__main__":
    main()
