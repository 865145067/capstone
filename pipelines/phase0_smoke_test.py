"""
Phase 0 smoke test: verify configs load, artifact dirs exist, optional torch/CUDA.

Run from project root:
  python pipelines/phase0_smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as ``python pipelines/phase0_smoke_test.py``
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.config_loader import (  # noqa: E402
    artifacts_dir,
    ensure_artifact_dirs,
    load_config,
    project_root,
)


def main() -> int:
    root = project_root()
    print(f"project_root: {root}")

    runtime = load_config("runtime_config")
    speech = load_config("speech_config")
    gesture = load_config("gesture_config")
    generation = load_config("generation_config")

    for name, d in (
        ("runtime_config", runtime),
        ("speech_config", speech),
        ("gesture_config", gesture),
        ("generation_config", generation),
    ):
        if not d:
            print(f"[FAIL] {name} missing or empty")
            return 1
        print(f"[OK]   {name} keys: {sorted(d.keys())}")

    created = ensure_artifact_dirs()
    art = artifacts_dir()
    print(f"[OK]   artifacts_dir: {art}")
    for p in created:
        if not p.is_dir():
            print(f"[FAIL] expected directory: {p}")
            return 1

    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"[OK]   torch {torch.__version__}; cuda_available={cuda}")
    except ImportError:
        print("[WARN] torch not installed (needed for training/inference)")

    print()
    print("Phase 0 minimum success criteria (manual):")
    print("  - Speech: Whisper transcribes a short .wav under configs/speech_config.yaml settings.")
    print("  - Gesture: after Phase 1, Top-1 or demo accuracy on a held-out split.")
    print("  - Generation: after Phase 3, a playable video path under artifacts/exports/.")
    print()
    print("Default gesture dataset for isolated signs: WLASL (set gesture_config data_root when ready).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
