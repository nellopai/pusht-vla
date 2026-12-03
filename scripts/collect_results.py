"""Collect all finished evaluations into results/ (committed, so every number in the README is traceable).

Usage: python scripts/collect_results.py
Reads outputs/eval/*_n100/ and writes:
  results/summary.csv            one row per evaluation run
  results/runs/<name>.json       overall metrics, per-episode max coverage and success, instruction used
"""

import csv
import json
import re
from pathlib import Path

EVAL_DIR = Path("outputs/eval")
OUT = Path("results")
(OUT / "runs").mkdir(parents=True, exist_ok=True)

DEMOS = {"full": 206, "full80k": 206, "full140k": 206, "full40k": 206, "pretrained": 206, "promptaug": 206, "subsetA": 21, "subsetB": 21, "subsetH": 103, "fullft": 206, "vlmft": 206, "visionft": 206, "visionftH": 103, "visionftA": 21}
NAME = re.compile(
    r"^(?P<policy>dp|smolvla)_(?P<data>pretrained|full80k|full140k|full40k|fullft|vlmft|visionftH|visionftA|visionft|full|promptaug|subset[ABH])"
    r"(?:_s(?P<seed>\d+))?(?:_(?P<step>\d{6}))?(?:_a(?P<actions>\d+))?"
    r"(?:_task-(?P<task>\w+))?(?:_flow(?P<flow>\d+))?(?:_(?P<sampler>ddpm|ddim)(?P<nsteps>\d+))?(?:_perturb-(?P<perturb>\w+))?_n\d+$"
)


def parse(name):
    """Split a run name like smolvla_subsetH_s2000_020000_a8_n100 into columns."""
    m = NAME.match(name)
    if not m:
        return {}
    g = m.groupdict()
    pretrained = g["data"] == "pretrained"
    return {
        "policy": "Diffusion Policy" if g["policy"] == "dp" else "SmolVLA",
        "training": "pretrained (lerobot/diffusion_pusht)" if pretrained
        else "instruction augmentation" if g["data"] == "promptaug"
        else "full fine-tuning (vision encoder and VLM unfrozen)" if g["data"] == "fullft"
        else "VLM unfrozen, vision encoder frozen" if g["data"] == "vlmft"
        else "vision encoder unfrozen, rest of VLM frozen" if g["data"].startswith("visionft") else "standard",
        "demos": DEMOS[g["data"]],
        "subset": g["data"] if g["data"].startswith("subset") else
        {"visionftH": "subsetH", "visionftA": "subsetA"}.get(g["data"], "all"),
        "planned_steps": 200000 if pretrained else {"full80k": 80000, "full140k": 140000, "full40k": 40000}.get(g["data"], 20000),
        "checkpoint_step": 200000 if pretrained else int(g["step"]),
        "seed": int(g["seed"]) if g["seed"] else "",
        "actions_per_chunk": int(g["actions"]) if g["actions"] else 8,
        "flow_steps": (int(g["flow"]) if g["flow"] else 10) if g["policy"] == "smolvla" else "",
        "dp_sampler": (f"{g['sampler'].upper()} {g['nsteps']}" if g["sampler"] else "DDPM 100") if g["policy"] == "dp" else "",
        "test_instruction": "n/a" if g["policy"] == "dp" else (g["task"] or "training sentence"),
        "perturbation": g["perturb"] or "none",
    }


rows = []
for run in sorted(EVAL_DIR.glob("*_n100")):
    info_path = run / "eval_info.json"
    if not info_path.exists():
        continue
    info = json.loads(info_path.read_text())
    overall = info["overall"]
    metrics = info["per_task"][0]["metrics"]
    task_file = run / "task_descriptions.json"
    task = next(iter(json.loads(task_file.read_text()).values())) if task_file.exists() else None
    if run.name.startswith("dp_"):
        task = "n/a (no language input)"
    lo, hi = overall["pc_success_ci95"]
    rows.append({
        "run": run.name,
        **parse(run.name),
        "n_episodes": overall["n_episodes"],
        "success_pct": round(overall["pc_success"], 1),
        "ci95_low": round(lo, 1),
        "ci95_high": round(hi, 1),
        "avg_max_coverage": round(overall["avg_max_reward"], 3),
        "instruction": task,
    })
    (OUT / "runs" / f"{run.name}.json").write_text(json.dumps({
        "overall": {k: v for k, v in overall.items() if "video" not in k},
        "max_rewards": metrics["max_rewards"],
        "successes": metrics["successes"],
        "instruction": task,
    }, indent=2))

with open(OUT / "summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['run']:50s} {r['success_pct']:5.1f}% [{r['ci95_low']}, {r['ci95_high']}]  cov {r['avg_max_coverage']}")
