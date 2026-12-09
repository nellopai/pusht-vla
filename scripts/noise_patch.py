"""Pixel-noise augmentation for SmolVLA's camera images during training (imported for its side effect).

Why: at 480x640 the frozen encoder's features move more under faint pixel noise (sigma 0.02) than under 0.1 s of
real motion (results/encoder_features_aloha.json), and frozen SmolVLA trained on 72x96 images succeeds far more
often (89% vs 74%) at the same training loss. Hypothesis: with 50 demonstrations the action expert fits
high-frequency feature variation that does not transfer to the states visited in closed loop. Adding fresh
Gaussian noise of that size to every training image makes such variation useless for predicting actions, while
keeping full resolution. Evaluation uses clean images (the patch is active only while gradients are enabled, i.e.
in training; lerobot-eval runs under no_grad/inference_mode, and eval scripts do not import this module).
"""

import torch

from lerobot.policies.smolvla import modeling_smolvla

SIGMA = 0.02  # pixel scale [0, 1]; the size used in the sensitivity measurement, fixed before seeing results
_resize_with_pad = modeling_smolvla.resize_with_pad


def _noise_then_resize(img, *args, **kwargs):
    if torch.is_grad_enabled():
        img = (img + SIGMA * torch.randn_like(img)).clamp(0, 1)
    return _resize_with_pad(img, *args, **kwargs)


modeling_smolvla.resize_with_pad = _noise_then_resize
print(f"[noise] training images get Gaussian pixel noise sigma={SIGMA} before resize-with-padding", flush=True)
