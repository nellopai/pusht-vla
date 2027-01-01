"""Collect all finished evaluations into results/ (committed, so every number in the README is traceable).

Usage: python scripts/collect_results.py
Reads outputs/eval/*_n100/ and writes:
  results/summary.csv            one row per evaluation run (task: PushT or ALOHA transfer cube)
  results/runs/<name>.json       overall metrics, per-episode max reward and success, instruction used
avg_max_reward is the mean per-episode maximum reward: block coverage (0-1) on PushT, the reached task stage (0-4;
4 = cube handed over) on ALOHA.
"""

import csv
import json
import re
from pathlib import Path

EVAL_DIR = Path("outputs/eval")
OUT = Path("results")
(OUT / "runs").mkdir(parents=True, exist_ok=True)

DEMOS = {"full": 206, "full80k": 206, "full140k": 206, "full40k": 206, "pretrained": 206, "promptaug": 206, "subsetA": 21, "subsetB": 21, "subsetH": 103, "fullft": 206, "vlmft": 206, "visionft": 206, "visionftH": 103, "visionftA": 21, "blur": 206, "blur40k": 206, "chunk16": 206}
NAME = re.compile(
    r"^(?P<policy>dp|smolvla|act)_(?P<data>pretrained|full80k|full140k|full40k|fullft|vlmft|visionftH|visionftA|visionft|blur40k|blur|chunk16|full|promptaug|subset[ABH])"
    r"(?:_s(?P<seed>\d+))?(?:_(?P<step>\d{6}))?(?:_a(?P<actions>\d+))?"
    r"(?:_task-(?P<task>\w+))?(?:_flow(?P<flow>\d+))?(?:_(?P<sampler>ddpm|ddim)(?P<nsteps>\d+))?(?:_perturb-(?P<perturb>\w+))?_n\d+$"
)


ALOHA_NAME = re.compile(
    r"^aloha_(?P<ins>ins_)?(?P<policy>act|dp60k|dp|frozenlr|frozennoise|frozenblur125|frozenblur500|frozenblur|visionftlr|frozen|visionft)_"
    r"(?:(?P<official>official)|s(?P<seed>\d+)_(?P<step>\d{6})"
    r"(?:_a(?P<actions>\d+))?(?:_test(?P<test>lr|full|codec))?(?:_perturb-(?P<perturb>dark|noise))?)_n\d+$"
)


def parse_aloha(name):
    """Split an ALOHA run name like aloha_frozen_s2000_020000_a40_n100 into columns (aloha_ins_...: insertion)."""
    g = ALOHA_NAME.match(name).groupdict()
    official = bool(g["official"])
    ins = bool(g["ins"])
    policy = {"act": "ACT", "dp": "Diffusion Policy", "dp60k": "Diffusion Policy"}.get(g["policy"], "SmolVLA")
    return {
        "task": "ALOHA insertion" if ins else "ALOHA transfer cube",
        "policy": policy,
        "training": ("pretrained (lerobot/act_aloha_sim_insertion_human)" if ins
                     else "pretrained (lerobot/act_aloha_sim_transfer_cube_human)") if official
        else "vision encoder unfrozen, rest of VLM frozen" if g["policy"].startswith("visionft")
        else "pixel-noise augmentation (sigma 0.02)" if g["policy"] == "frozennoise" else "standard",
        "image": "downsampled to 72x96 (PushT resolution)" if g["policy"].endswith("lr")
        else {"frozenblur": "480x640, Gaussian blur sigma 2.5 px", "frozenblur125": "480x640, Gaussian blur sigma 1.25 px",
              "frozenblur500": "480x640, Gaussian blur sigma 5 px"}.get(g["policy"], "480x640"),
        "test_image": "downsampled to 72x96 (PushT resolution)" if g["test"] == "lr"
        else "480x640" if g["test"] == "full"
        else "AV1 round trip like the dataset videos, then as training" if g["test"] == "codec"
        else "same as training",
        "demos": 50,
        "subset": "all",
        "planned_steps": 100000 if g["policy"] == "act" else 60000 if g["policy"] == "dp60k" else 20000,
        "checkpoint_step": 100000 if official else int(g["step"]),
        "seed": int(g["seed"]) if g["seed"] else "",
        "actions_per_chunk": int(g["actions"]) if g["actions"] else 100 if policy == "ACT" else 40,
        "flow_steps": 10 if policy == "SmolVLA" else "",
        "dp_sampler": "DDPM 100" if policy == "Diffusion Policy" else "",
        "test_instruction": "training sentence" if policy == "SmolVLA" else "n/a",
        "perturbation": g["perturb"] or "none",
    }


def parse(name):
    """Split a run name like smolvla_subsetH_s2000_020000_a8_n100 into columns."""
    if name.startswith("aloha_"):
        return parse_aloha(name)
    m = NAME.match(name)
    if not m:
        return {}
    g = m.groupdict()
    pretrained = g["data"] == "pretrained"
    return {
        "task": "PushT",
        "image": "96x96, Gaussian blur sigma 0.375 px" if g["data"].startswith("blur") else "96x96",
        "test_image": "same as training",
        "policy": {"dp": "Diffusion Policy", "act": "ACT"}.get(g["policy"], "SmolVLA"),
        "training": "pretrained (lerobot/diffusion_pusht)" if pretrained
        else "instruction augmentation" if g["data"] == "promptaug"
        else "full fine-tuning (vision encoder and VLM unfrozen)" if g["data"] == "fullft"
        else "VLM unfrozen, vision encoder frozen" if g["data"] == "vlmft"
        else "vision encoder unfrozen, rest of VLM frozen" if g["data"].startswith("visionft")
        else "ACT chunk 16 (default 100)" if g["data"] == "chunk16" else "standard",
        "demos": DEMOS[g["data"]],
        "subset": g["data"] if g["data"].startswith("subset") else
        {"visionftH": "subsetH", "visionftA": "subsetA"}.get(g["data"], "all"),
        "planned_steps": 200000 if pretrained or g["policy"] == "act"
        else {"full80k": 80000, "full140k": 140000, "full40k": 40000, "blur40k": 40000}.get(g["data"], 20000),
        "checkpoint_step": 200000 if pretrained else int(g["step"]),
        "seed": int(g["seed"]) if g["seed"] else "",
        "actions_per_chunk": int(g["actions"]) if g["actions"] else 8,
        "flow_steps": (int(g["flow"]) if g["flow"] else 10) if g["policy"] == "smolvla" else "",
        "dp_sampler": (f"{g['sampler'].upper()} {g['nsteps']}" if g["sampler"] else "DDPM 100") if g["policy"] == "dp" else "",
        "test_instruction": "n/a" if g["policy"] in ("dp", "act") else (g["task"] or "training sentence"),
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
    if run.name.startswith(("dp_", "act_", "aloha_act", "aloha_dp")):
        task = "n/a (no language input)"
    lo, hi = overall["pc_success_ci95"]
    rows.append({
        "run": run.name,
        **parse(run.name),
        "n_episodes": overall["n_episodes"],
        "success_pct": round(overall["pc_success"], 1),
        "ci95_low": round(lo, 1),
        "ci95_high": round(hi, 1),
        "avg_max_reward": round(overall["avg_max_reward"], 3),
        "instruction": task,
    })
    (OUT / "runs" / f"{run.name}.json").write_text(json.dumps({
        "overall": {k: v for k, v in overall.items() if "video" not in k},
        "max_rewards": metrics["max_rewards"],
        "successes": metrics["successes"],
        "instruction": task,
    }, indent=2))

with open(OUT / "summary.csv", "w", newline="") as f:
    fields = ["run", "task", "policy", "training", "image", "test_image", "demos", "subset", "planned_steps",
              "checkpoint_step", "seed", "actions_per_chunk", "flow_steps", "dp_sampler", "test_instruction",
              "perturbation", "n_episodes", "success_pct", "ci95_low", "ci95_high", "avg_max_reward", "instruction"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['run']:50s} {r['success_pct']:5.1f}% [{r['ci95_low']}, {r['ci95_high']}]  max reward {r['avg_max_reward']}")
