"""Figures from results/summary.csv (run scripts/collect_results.py first).

Usage: python scripts/make_plots.py      -> results/figures/*.png (README) and *.pdf (paper)

Figure 1 (training_curves): success vs. training, all 206 demos, in two panels with the same y-axis:
  (a) per training step, (b) per hour of training on the laptop GPU (RTX 4060 Laptop, batch 32).
  Equal steps favours SmolVLA; equal time doesn't. Thin line = mean over seeds, dots = single seeds.
Figure 2 (data_scaling): success vs. number of demos at the same budget (20k steps, batch 32).
Figure aloha_resolution: frozen SmolVLA on ALOHA transfer cube, success per training/test image condition.
"""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results/figures")
SEC_PER_STEP = {"Diffusion Policy": 0.21, "SmolVLA": 0.80}  # laptop GPU, batch 32 (training logs)

# Colours: default validated categorical slots 1-2 (blue, orange); marker shape and labels as second cue
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#52514e"
AQUA = "#00b894"  # categorical slot 3
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
})


def load():
    """PushT rows with unmodified 96x96 images (the blurred SmolVLA runs are reported in tables only)."""
    return [r for r in csv.DictReader(open("results/summary.csv"))
            if r.get("policy") and r["task"] == "PushT" and r["image"] == "96x96"]


def curve(rows, **match):
    """{checkpoint_step: [success of each seed]} for standard training with the training instruction."""
    out = defaultdict(list)
    for r in rows:
        if all(str(r[k]) == str(v) for k, v in match.items()) and r["actions_per_chunk"] == "8" \
                and r["flow_steps"] in ("", "10") and r["test_instruction"] in ("n/a", "training sentence") \
                and r.get("perturbation", "none") == "none" and r.get("dp_sampler", "") in ("", "DDPM 100"):
            out[int(r["checkpoint_step"])].append(float(r["success_pct"]))
    return dict(sorted(out.items()))


SERIES = [  # label, policy, planned steps, colour, line style, marker, marker fill
    ("SmolVLA (fine-tuned, 20k-step schedule)", "SmolVLA", 20000, BLUE, "-", "o", BLUE),
    ("Diffusion Policy (from scratch, 80k-step schedule)", "Diffusion Policy", 80000, ORANGE, "-", "s", ORANGE),
    ("Diffusion Policy (from scratch, 20k-step schedule)", "Diffusion Policy", 20000, ORANGE, "--", "s", SURFACE),
]


def training_curves(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, per_hour in zip(axes, [False, True]):
        for label, policy, planned, color, ls, marker, fill in SERIES:
            c = curve(rows, policy=policy, demos=206, training="standard", planned_steps=planned)
            if not c:
                continue
            scale = (SEC_PER_STEP[policy] / 3600) if per_hour else 1 / 1000
            xs = [s * scale for s in c]
            ax.plot(xs, [mean(v) for v in c.values()], ls, color=color, lw=2, marker=marker, ms=7,
                    mfc=fill, mec=color, mew=1.5, label=label, zorder=3)
            for x, vals in zip(xs, c.values()):
                if len(vals) > 1:
                    ax.scatter([x] * len(vals), vals, s=14, color=color, alpha=0.45, lw=0, zorder=2)
        pre = [float(r["success_pct"]) for r in rows if r["run"] == "dp_pretrained_n100"]
        if pre:
            ax.axhline(pre[0], color=INK2, lw=1, ls=":", zorder=1)
            if not per_hour:
                ax.text(0.02, pre[0] + 1.5, f"DP pretrained (200k steps, batch 64): {pre[0]:.0f}%",
                        transform=ax.get_yaxis_transform(), color=INK2, fontsize=8.5, ha="left")
        ax.set_xlabel("training time on laptop GPU (hours)" if per_hour else "training steps (thousands, batch 32)")
        ax.set_title("(b) equal training time" if per_hour else "(a) equal training steps", loc="left")
        ax.set_ylim(0, 75)
    axes[0].set_ylabel("success rate (%), 100 episodes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5)
    fig.suptitle("PushT, all 206 demos: line = mean over training seeds, dots = single seeds",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "training_curves")


# Per-step training cost relative to one Diffusion Policy step, measured alone on the same 48 GB GPU, batch 32
# (outputs/logs/remote/speedfinal_*.log: 0.072 / 0.277 / 0.481 / 0.509 s per step; ACT 0.055 s, measured later the
# same way, with a Diffusion Policy recheck at 0.072 s: speedfinal_act.log, speedfinal_dp_recheck.log).
COST = {"Diffusion Policy": 1.0, "ACT": 0.055 / 0.072, "standard": 0.277 / 0.072,
        "vision encoder unfrozen, rest of VLM frozen": 0.481 / 0.072,
        "full fine-tuning (vision encoder and VLM unfrozen)": 0.509 / 0.072}


def runs_curve(rows, policy, training, planned):
    out = defaultdict(list)
    for r in rows:
        if (r["policy"] == policy and r["training"] == training and r["planned_steps"] == str(planned)
                and r["demos"] == "206" and r["actions_per_chunk"] == "8" and r["flow_steps"] in ("", "10")
                and r["test_instruction"] in ("n/a", "training sentence") and r.get("perturbation") == "none"
                and r.get("dp_sampler", "") in ("", "DDPM 100")):
            out[int(r["checkpoint_step"])].append(float(r["success_pct"]))
    return dict(sorted(out.items()))


def equal_cost(rows):
    series = [  # label, policy, training, planned steps, colour, line style, marker
        ("Diffusion Policy, from scratch", "Diffusion Policy", "standard", 140000, ORANGE, "-", "s"),
        ("Diffusion Policy (80k-step schedule)", "Diffusion Policy", "standard", 80000, ORANGE, ":", "s"),
        ("ACT, from scratch", "ACT", "standard", 200000, AQUA, "-", "v"),
        ("SmolVLA, frozen (default recipe)", "SmolVLA", "standard", 40000, BLUE, "--", "o"),
        ("SmolVLA, vision encoder unfrozen", "SmolVLA", "vision encoder unfrozen, rest of VLM frozen", 20000, BLUE, "-", "D"),
        ("SmolVLA, everything unfrozen", "SmolVLA", "full fine-tuning (vision encoder and VLM unfrozen)", 20000, GREY, "-", "^"),
    ]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for label, policy, training, planned, color, ls, marker in series:
        c = runs_curve(rows, policy, training, planned)
        if not c:
            continue
        cost = COST[policy] if policy in COST else COST[training]
        xs = [s * cost / 1000 for s in c]
        ax.plot(xs, [mean(v) for v in c.values()], ls, color=color, lw=2, marker=marker, ms=6, label=label, zorder=3)
        for x, vals in zip(xs, c.values()):
            ax.scatter([x] * len(vals), vals, s=12, color=color, alpha=0.4, lw=0, zorder=2)
    ax.set_xlabel("training cost (thousands of Diffusion-Policy-step equivalents, batch 32)")
    ax.set_ylabel("success rate (%), 100 episodes")
    ax.set_ylim(0, 80)
    ax.set_xlim(0, 165)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("All 206 demos: line = mean over 3-4 training seeds, dots = single seeds", loc="left",
                 fontsize=9.5, color=INK2)
    fig.tight_layout()
    save(fig, "equal_cost")


def data_scaling(rows):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for policy, color, marker in [("SmolVLA", BLUE, "o"), ("Diffusion Policy", ORANGE, "s")]:
        pts = {}
        for demos in (21, 103, 206):
            c = curve(rows, policy=policy, demos=demos, training="standard", planned_steps=20000)
            if 20000 in c:
                pts[demos] = c[20000]
        if not pts:
            continue
        ax.plot(list(pts), [mean(v) for v in pts.values()], "-", color=color, lw=2, marker=marker, ms=7, label=policy)
        for d, vals in pts.items():
            if len(vals) > 1:
                ax.scatter([d] * len(vals), vals, s=14, color=color, alpha=0.45, lw=0)
        last = max(pts)
        ax.annotate(policy, (last, mean(pts[last])), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xticks([21, 103, 206], ["21\n(10%)", "103\n(50%)", "206\n(100%)"])
    ax.set_xlim(0, 260)
    ax.set_ylim(0, 60)
    ax.set_xlabel("demonstrations used for training")
    ax.set_ylabel("success rate (%), 100 episodes")
    ax.set_title("Same budget: 20k steps, batch 32", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "data_scaling")


ALOHA_ROWS = [  # label, run prefix, run suffix, colour (= training images)
    ("test 480×640", "aloha_frozen", "020000_a40_n100", BLUE),
    ("test 72×96", "aloha_frozen", "020000_a40_testlr_n100", BLUE),
    ("test 480×640, AV1 round trip", "aloha_frozen", "020000_a40_testcodec_n100", BLUE),
    ("test 72×96", "aloha_frozenlr", "020000_a40_n100", ORANGE),
    ("test 480×640", "aloha_frozenlr", "020000_a40_testfull_n100", ORANGE),
    ("test AV1 round trip, then 72×96", "aloha_frozenlr", "020000_a40_testcodec_n100", ORANGE),
    ("test 480×640, blurred", "aloha_frozenblur", "020000_a40_n100", AQUA),
    ("test 480×640", "aloha_frozennoise", "020000_a40_n100", GREY),
]
ALOHA_GROUPS = {"aloha_frozen": "trained on 480×640", "aloha_frozenlr": "trained on 72×96",
                "aloha_frozenblur": "trained on 480×640, blurred (σ = 2.5 px)",
                "aloha_frozennoise": "trained on 480×640 + pixel noise"}


def aloha_resolution(all_rows):
    succ = {r["run"]: float(r["success_pct"]) for r in all_rows if r["run"].startswith("aloha_")}
    items = []
    for label, prefix, suffix, color in ALOHA_ROWS:
        vals = [succ[k] for s in (1000, 2000, 3000) if (k := f"{prefix}_s{s}_{suffix}") in succ]
        if vals:
            items.append((label, prefix, color, vals))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(items) + 1.4))
    y, ys, prev = 0.0, [], None
    for label, prefix, color, vals in items:
        if prev is not None and prefix != prev:
            y += 0.6  # gap between training conditions
        ys.append(y)
        m = mean(vals)
        ax.barh(y, m, height=0.62, color=color, alpha=0.85, zorder=2)
        ax.scatter(vals, [y] * len(vals), s=16, color=INK, alpha=0.6, lw=0, zorder=3)
        ax.text(max(m, *vals) + 2, y, f"{m:.0f}%", va="center", ha="left", fontsize=9, color=INK, zorder=4)
        if prefix != prev:
            ax.text(-1, y - 0.55, ALOHA_GROUPS[prefix], ha="right", va="center", fontsize=9, color=INK,
                    fontweight="bold", transform=ax.transData)
        prev = prefix
        y += 1.0
    ax.set_yticks(ys, [it[0] for it in items], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("success rate (%), 100 episodes; bar = mean of 3 training seeds, dots = single seeds")
    ax.set_title("Frozen SmolVLA on ALOHA transfer cube: training vs. test images", loc="left",
                 fontsize=9.5, color=INK2)
    fig.tight_layout()
    save(fig, "aloha_resolution")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.png/.pdf")


if __name__ == "__main__":
    rows = load()
    training_curves(rows)
    data_scaling(rows)
    equal_cost(rows)
    aloha_resolution(list(csv.DictReader(open("results/summary.csv"))))
