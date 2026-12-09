"""Pass SmolVLA's camera images through the dataset's video codec at test time (imported for its side effect).

Why: the ALOHA demonstrations are stored as AV1 video (yuv420p, CRF 30, keyframe every 2 frames, LeRobot's default
encoder settings), so the policy is trained on decoded, compressed frames, but in the simulator it sees raw renders.
At 480x640 the frozen encoder reacts more to faint pixel noise than to 0.1 s of real motion
(results/encoder_features_aloha.json), so this train/test codec gap may cost success. This patch closes the gap at
test time: every image is AV1-encoded and decoded with the same settings before SmolVLA's usual preprocessing.

Each frame is coded on its own (an intra frame); in the dataset every other frame is an intra frame and the rest
are predicted from it at similar quality.
"""

import os
from fractions import Fraction

os.environ.setdefault("SVT_LOG", "1")  # SVT-AV1: errors only (it prints its config for every encoder otherwise)

import av
import numpy as np
import torch

from lerobot.configs.video import RGBEncoderConfig
from lerobot.policies.smolvla import modeling_smolvla

_CFG = RGBEncoderConfig()  # LeRobot's defaults: libsvtav1, yuv420p, crf 30, g 2, default preset
_OPTIONS = _CFG.get_codec_options(as_strings=True)
STATS = {"frames": 0, "bytes": 0}


def av1_roundtrip(frame: np.ndarray) -> np.ndarray:
    """frame: HxWx3 uint8 RGB -> the same frame after AV1 encode + decode (dataset settings)."""
    h, w, _ = frame.shape
    enc = av.CodecContext.create(_CFG.vcodec, "w")
    enc.width, enc.height, enc.pix_fmt = w, h, _CFG.pix_fmt
    enc.time_base = Fraction(1, 50)
    enc.options = _OPTIONS
    packets = enc.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")) + enc.encode(None)
    STATS["frames"] += 1
    STATS["bytes"] += sum(p.size for p in packets)
    dec = av.CodecContext.create("libdav1d" if "libdav1d" in av.codecs_available else "av1", "r")
    out = []
    for p in packets:
        out += dec.decode(p)
    out += dec.decode(None)
    return out[-1].to_ndarray(format="rgb24")


def roundtrip_batch(img: torch.Tensor) -> torch.Tensor:
    """img: [B, 3, H, W] float in [0, 1] -> same shape after the codec round trip."""
    u8 = (img.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    out = np.stack([av1_roundtrip(f) for f in u8])
    return torch.from_numpy(out).to(img.device).permute(0, 3, 1, 2).float() / 255.0


if os.environ.get("CODEC_PATCH_ACTIVE", "1") == "1":
    _resize_with_pad = modeling_smolvla.resize_with_pad

    def _codec_then_resize(img, *args, **kwargs):
        return _resize_with_pad(roundtrip_batch(img), *args, **kwargs)

    modeling_smolvla.resize_with_pad = _codec_then_resize
    print(f"[codec] SmolVLA images AV1 round-tripped before resize-with-padding ({_CFG.vcodec}, {_OPTIONS})", flush=True)
