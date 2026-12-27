"""Blur SmolVLA's camera images at full resolution (imported for its side effect; training and evaluation).

Why: frozen SmolVLA on ALOHA succeeds more often when its images are downsampled to 72x96 (89% vs. 74%). At the
feature level, a Gaussian blur at 480x640 has nearly the same effect as the downsampling (faint pixel noise moves the
features 0.3x as far as real motion, vs. 0.2x at 72x96 and 1.6x unblurred; linear probes unchanged;
results/encoder_features_aloha_blur.json). This patch tests whether removing fine detail alone, keeping the 480x640
pixel grid, gives the gain. sigma = 2.5 px puts the filter's half-power point at the Nyquist frequency of 72x96
(downsampling factor ~6.7); fixed before the runs. Applied in SmolVLA's image preprocessing, identically in
training and evaluation, before the usual resize-with-padding to 512x512.

PushT (env BLUR_SIGMA=0.375): the same rule scaled to PushT's 96x96 images (2.5 px x 96/640). PushT is already at
the resolution the ALOHA filter keeps, so the predicted result, fixed before the runs, is no change.
"""

import os

import torch
import torch.nn.functional as F

from lerobot.policies.smolvla import modeling_smolvla

SIGMA = float(os.environ.get("BLUR_SIGMA", "2.5"))


def gaussian_blur(img, sigma=SIGMA):
    """Separable Gaussian blur of [B, C, H, W], reflect padding (same as scripts/encoder_features_aloha.py)."""
    r = int(4 * sigma)
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-x**2 / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(img.shape[1], 1, 1, 1)
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k, groups=img.shape[1])
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.transpose(2, 3), groups=img.shape[1])


_resize_with_pad = modeling_smolvla.resize_with_pad


def _blur_then_resize(img, *args, **kwargs):
    return _resize_with_pad(gaussian_blur(img), *args, **kwargs)


modeling_smolvla.resize_with_pad = _blur_then_resize
print(f"[blur] SmolVLA images Gaussian-blurred (sigma={SIGMA} px) before resize-with-padding", flush=True)
