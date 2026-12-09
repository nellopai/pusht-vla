"""Degrade SmolVLA's camera images to PushT's resolution (imported for its side effect).

Why: on PushT (96x96 synthetic 2D images) adapting the vision encoder was essential; on ALOHA (480x640 rendered 3D
scenes) it brought nothing. The two tasks differ in more than their images. This patch isolates image resolution:
same ALOHA task and demonstrations, but every image is first downsampled so that its long side is 96 px (72x96,
aspect ratio kept), then SmolVLA's usual resize-with-padding brings it to 512x512 -- the same 5.3x upscaling as
PushT's 96x96 images. Applied in SmolVLA's prepare_images, i.e. identically in training and evaluation.
"""

import torch.nn.functional as F

from lerobot.policies.smolvla import modeling_smolvla

LOW_RES = (72, 96)  # (height, width)
_resize_with_pad = modeling_smolvla.resize_with_pad


def _degrade_then_resize(img, *args, **kwargs):
    img = F.interpolate(img, size=LOW_RES, mode="area")  # anti-aliased downsampling
    return _resize_with_pad(img, *args, **kwargs)


modeling_smolvla.resize_with_pad = _degrade_then_resize
print(f"[lowres] SmolVLA images downsampled to {LOW_RES[0]}x{LOW_RES[1]} before resize-with-padding", flush=True)
