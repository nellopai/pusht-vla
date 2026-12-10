"""lerobot-train for SmolVLA with images blurred at full resolution (see scripts/blur_patch.py).

Usage (via scripts/train_smolvla_aloha.sh, which passes the remaining arguments):
  LEROBOT_TRAIN="python scripts/train_smolvla_blur.py" bash scripts/train_smolvla_aloha.sh <run_name> --seed=<seed>
"""

import blur_patch  # noqa: F401  (patches SmolVLA's image resizing)
import lerobot.scripts.lerobot_train as lerobot_train

if __name__ == "__main__":
    lerobot_train.main()
