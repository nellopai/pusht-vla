"""lerobot-eval on ALOHA transfer cube under a visual perturbation never seen in training (as eval_perturbed.py on PushT).

Usage: python scripts/eval_perturbed_aloha.py --perturb <dark|noise> [--task "..."] [--blur] [lerobot-eval args...]
  dark:   image brightness x 0.6 (dimmer lighting)
  noise:  additive Gaussian pixel noise, sigma = 25 (of 255), fixed seed per environment (camera noise)
  --task: instruction for SmolVLA (ignored by ACT and Diffusion Policy)
  --blur: also apply the training-time Gaussian blur (scripts/blur_patch.py) after the perturbation, for the
          blur-trained SmolVLA models: the camera image is perturbed, then preprocessed as in training.

Same strengths as on PushT, applied to the 480x640 render (AlohaEnv._format_raw_obs). Settings go through
environment variables because the simulator worker processes re-import this file without our arguments.
"""

import os
import sys

import gymnasium as gym
import numpy as np

if __name__ == "__main__":
    for flag, var in (("--perturb", "ALOHA_PERTURB"), ("--task", "ALOHA_EVAL_TASK")):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            os.environ[var] = sys.argv[i + 1]
            del sys.argv[i : i + 2]
    if "--blur" in sys.argv:
        os.environ["ALOHA_BLUR"] = "1"
        sys.argv.remove("--blur")
PERTURB = os.environ.get("ALOHA_PERTURB", "none")
gym.Wrapper.task_description = os.environ.get("ALOHA_EVAL_TASK", "")  # see eval_smolvla.py
if os.environ.get("ALOHA_BLUR") == "1":
    import blur_patch  # noqa: F401  (patches SmolVLA's image preprocessing in this process)

from gym_aloha.env import AlohaEnv  # noqa: E402

_format_raw_obs = AlohaEnv._format_raw_obs


def _perturb(env, img):
    if PERTURB == "dark":
        return (img.astype(np.float32) * 0.6).round().astype(np.uint8)
    if PERTURB == "noise":
        if not hasattr(env, "_noise_rng"):
            env._noise_rng = np.random.default_rng(0)
        noisy = img.astype(np.float32) + env._noise_rng.normal(0, 25, img.shape)
        return np.clip(noisy, 0, 255).round().astype(np.uint8)
    return img


def _perturbed_format_raw_obs(self, raw_obs):
    obs = _format_raw_obs(self, raw_obs)
    images = obs["pixels"] if "pixels" in obs else obs
    images["top"] = _perturb(self, images["top"])
    return obs


AlohaEnv._format_raw_obs = _perturbed_format_raw_obs  # module level: the worker processes need the patch too

if __name__ == "__main__":
    print(f"[eval_perturbed_aloha] perturbation: {PERTURB}, blur: {os.environ.get('ALOHA_BLUR') == '1'}, "
          f"instruction: {gym.Wrapper.task_description!r}", flush=True)
    from lerobot.scripts.lerobot_eval import main

    main()
