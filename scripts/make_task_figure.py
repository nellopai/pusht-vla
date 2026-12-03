"""Figure of the PushT observation as the policies see it: clean, darkened and noisy (step 5b perturbations).

Usage: python scripts/make_task_figure.py      -> paper/figures/pusht_observations.pdf
Uses the first evaluation start position (environment seed 1000) and the perturbations of eval_perturbed.py.
"""

import os
import sys

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the environment)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(__file__))
import eval_perturbed  # noqa: E402  (patches PushTEnv._render; the perturbation is read from PERTURB)

PANELS = [("none", "clean"), ("dark", "dark (brightness ×0.6)"), ("noise", "noise (σ = 25)")]

frames = {}
for perturb, _ in PANELS:
    eval_perturbed.PERTURB = perturb
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    obs, _ = env.reset(seed=1000)
    frames[perturb] = obs["pixels"]
    env.close()

plt.rcParams.update({"font.size": 9, "figure.facecolor": "white"})
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))
for ax, (perturb, title) in zip(axes, PANELS):
    ax.imshow(frames[perturb], interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
fig.tight_layout()
os.makedirs("paper/figures", exist_ok=True)
fig.savefig("paper/figures/pusht_observations.pdf", bbox_inches="tight")
print("wrote paper/figures/pusht_observations.pdf")
