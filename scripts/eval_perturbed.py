"""Step 5b: lerobot-eval under a visual perturbation the policy never saw in training.

Usage: python scripts/eval_perturbed.py --perturb <dark|noise> [--task "..."] [lerobot-eval args...]
  dark:  image brightness x 0.6 (dimmer lighting)
  noise: additive Gaussian pixel noise, sigma = 25 (of 255), fixed seed per environment (camera noise)
Works for both policies; for SmolVLA it also sets the training instruction (see eval_smolvla.py).

How: PushT renders every image observation in PushTEnv._render(); the wrapper perturbs its output.
Settings go through environment variables because the simulator worker processes re-import this file
without our command-line arguments. Recorded videos show the perturbed images.
"""

import os
import sys

import gymnasium as gym
import numpy as np
from gym_pusht.envs.pusht import PushTEnv

TRAIN_TASK = "Push the T-shaped block onto the T-shaped target."
if __name__ == "__main__":
    for flag, var in (("--perturb", "PUSHT_PERTURB"), ("--task", "PUSHT_EVAL_TASK")):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            os.environ[var] = sys.argv[i + 1]
            del sys.argv[i : i + 2]
PERTURB = os.environ.get("PUSHT_PERTURB", "none")
gym.Wrapper.task_description = os.environ.get("PUSHT_EVAL_TASK", TRAIN_TASK)  # see eval_smolvla.py

_render = PushTEnv._render


def _perturbed_render(self, *args, **kwargs):
    img = _render(self, *args, **kwargs)
    if PERTURB == "dark":
        return (img.astype(np.float32) * 0.6).round().astype(np.uint8)
    if PERTURB == "noise":
        if not hasattr(self, "_noise_rng"):
            self._noise_rng = np.random.default_rng(0)
        noisy = img.astype(np.float32) + self._noise_rng.normal(0, 25, img.shape)
        return np.clip(noisy, 0, 255).round().astype(np.uint8)
    return img


PushTEnv._render = _perturbed_render  # module level: the worker processes need the patch too

if __name__ == "__main__":
    print(f"[eval_perturbed] perturbation: {PERTURB}, instruction: {gym.Wrapper.task_description!r}")
    from lerobot.scripts.lerobot_eval import main
    main()
