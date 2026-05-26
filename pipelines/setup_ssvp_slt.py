"""
Bootstrap SSVP-SLT (facebookresearch/ssvp_slt) next to your data root.

This does NOT install conda deps (see upstream INSTALL.md). It only:
  - clones the repo if missing
  - writes a short pointer file with official steps

Official docs:
  - https://github.com/facebookresearch/ssvp_slt/blob/main/INSTALL.md
  - https://github.com/facebookresearch/ssvp_slt/blob/main/DATASETS.md
  - https://github.com/facebookresearch/ssvp_slt/blob/main/translation/README.md

Usage:
  python pipelines/setup_ssvp_slt.py
  python pipelines/setup_ssvp_slt.py --root D:/capstone_data
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO = "https://github.com/facebookresearch/ssvp_slt.git"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/capstone_data"))
    args = parser.parse_args()

    third = args.root / "third_party" / "ssvp_slt"
    third.parent.mkdir(parents=True, exist_ok=True)

    if not (third / ".git").is_dir():
        print(f"Cloning {_REPO} -> {third}")
        subprocess.run(["git", "clone", "--depth", "1", _REPO, str(third)], check=True)
    else:
        print(f"Already present: {third}")

    notes = third / "CAPSTONE_NEXT_STEPS.txt"
    notes.write_text(
        "SSVP-SLT deployment (read upstream docs in this repo):\n\n"
        "1) Follow INSTALL.md (conda env, PyTorch, fairseq-sl, pip install -e .)\n"
        "2) Prepare How2Sign per DATASETS.md (full frontal RGB + manual re-align timestamps).\n"
        "3) Translation train/eval: translation/README.md\n\n"
        "Note: upstream targets Linux + CUDA; Windows may need WSL2 for a smooth path.\n",
        encoding="utf-8",
    )
    print(f"Wrote {notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
