"""scripts/eval_smolvla.py with images blurred at full resolution (see scripts/blur_patch.py).

Usage: python scripts/eval_smolvla_blur.py --task "..." [lerobot-eval args...]
"""

import runpy
from pathlib import Path

import blur_patch  # noqa: F401  (patches SmolVLA's image resizing; the policy runs in this process)

EVAL = str(Path(__file__).with_name("eval_smolvla.py"))
# Simulator worker processes re-import the main module; eval_smolvla's module-level instruction patch must run there
# too (the instruction itself is passed through an environment variable, see eval_smolvla.py).
runpy.run_path(EVAL, run_name="__main__" if __name__ == "__main__" else "eval_smolvla_worker")
