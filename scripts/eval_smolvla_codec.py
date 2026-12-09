"""scripts/eval_smolvla.py with images AV1 round-tripped like the dataset videos (see scripts/codec_patch.py).

Usage: [LOWRES=1] python scripts/eval_smolvla_codec.py --task "..." [lerobot-eval args...]
LOWRES=1 also applies scripts/lowres_patch.py, after the codec (as for the dataset: compressed at 480x640, then
downsampled in training).
"""

import os
import runpy
from pathlib import Path

if os.environ.get("LOWRES") == "1":
    import lowres_patch  # noqa: F401  (patched first, so it runs after the codec)
import codec_patch  # noqa: F401  (patches SmolVLA's image resizing; the policy runs in this process)

EVAL = str(Path(__file__).with_name("eval_smolvla.py"))
# Simulator worker processes re-import the main module; eval_smolvla's module-level instruction patch must run there
# too (the instruction itself is passed through an environment variable, see eval_smolvla.py).
runpy.run_path(EVAL, run_name="__main__" if __name__ == "__main__" else "eval_smolvla_worker")
