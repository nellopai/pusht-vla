"""Run lerobot-train for SmolVLA with only the vision encoder and the action expert trainable.

Usage (via scripts/train_smolvla.sh, which passes the remaining arguments):
  LEROBOT_TRAIN="python scripts/train_smolvla_visionft.py" bash scripts/train_smolvla.sh <run_name> \
      --policy.train_expert_only=true --policy.freeze_vision_encoder=false [...]

Why: unfreezing the whole VLM (vision encoder + language/fusion layers) raised PushT success from ~42% to
69%, while unfreezing only the language/fusion layers changed nothing. So the gain should come from the
~87M-parameter vision encoder. Training just that part (plus the action expert) needs far less optimizer
memory than full fine-tuning. LeRobot 0.7 has no flag for this combination (train_expert_only freezes the
whole VLM, vision encoder included), so we re-enable the vision encoder's gradients right after SmolVLA
applies its freezing (SmolVLMWithExpertModel.set_requires_grad, called once at model construction).
"""

import atexit

import torch

from lerobot.policies.smolvla import smolvlm_with_expert
import lerobot.scripts.lerobot_train as lerobot_train

_set_requires_grad = smolvlm_with_expert.SmolVLMWithExpertModel.set_requires_grad


def _set_requires_grad_vision_trainable(self):
    _set_requires_grad(self)
    for param in self.get_vlm_model().vision_model.parameters():
        param.requires_grad = True


smolvlm_with_expert.SmolVLMWithExpertModel.set_requires_grad = _set_requires_grad_vision_trainable

if __name__ == "__main__":
    print("[visionft] vision encoder and action expert trainable, rest of the VLM frozen")
    atexit.register(lambda: print(f"[visionft] peak GPU memory allocated: "
                                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True))
    lerobot_train.main()
