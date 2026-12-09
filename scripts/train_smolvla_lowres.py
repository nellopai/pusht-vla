"""lerobot-train for SmolVLA with images degraded to PushT's resolution (see scripts/lowres_patch.py).

Usage (via scripts/train_smolvla_aloha.sh, which passes the remaining arguments):
  LEROBOT_TRAIN="python scripts/train_smolvla_lowres.py" bash scripts/train_smolvla_aloha.sh <run_name> [...]
  LEROBOT_TRAIN="python scripts/train_smolvla_lowres.py --visionft" bash scripts/train_smolvla_aloha.sh <run_name> \
      --policy.train_expert_only=true --policy.freeze_vision_encoder=false [...]
--visionft also makes the vision encoder trainable (as scripts/train_smolvla_visionft.py).
"""

import sys

import lowres_patch  # noqa: F401  (patches SmolVLA's image resizing)
import lerobot.scripts.lerobot_train as lerobot_train

if __name__ == "__main__":
    if "--visionft" in sys.argv:
        sys.argv.remove("--visionft")
        import train_smolvla_visionft  # noqa: F401  (patches set_requires_grad on import)
    lerobot_train.main()
