"""
Build a WLASL JSON that **drops every instance whose video_id is not on disk**
(under ``huggingface/data`` or ``extra_videos``). Glosses with zero remaining
instances are removed.

Input JSON resolution:
  1. ``<start_kit>/WLASL_v0.3.source.json`` if it exists (full metadata for downloads)
  2. else ``<start_kit>/WLASL_v0.3.json``

  ``download_wlasl_missing.py`` uses the same rule so it always tries to fill from the **full** list
  while training can point at the pruned ``WLASL_v0.3.json``.

Examples:
  python pipelines/prune_wlasl_json_to_disk.py --root D:/capstone_data/wlasl
  python pipelines/prune_wlasl_json_to_disk.py --root D:/capstone_data/wlasl --replace-original

``--replace-original`` writes the pruned list to ``WLASL_v0.3.json`` (for training) and ensures
``WLASL_v0.3.source.json`` keeps the pre-replace full copy (once) for future download runs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _stems_on_disk(hf_data: Path, extra: Path) -> set[str]:
    out: set[str] = set()
    for root in (hf_data, extra):
        if root.is_dir():
            for p in root.rglob("*.mp4"):
                out.add(p.stem)
    return out


def _start_kit(root: Path) -> Path:
    return root / "wlasl_repo" / "start_kit"


def _resolve_input_json(root: Path) -> Path:
    sk = _start_kit(root)
    src = sk / "WLASL_v0.3.source.json"
    default = sk / "WLASL_v0.3.json"
    if src.is_file():
        return src
    return default


def _ensure_source_copy(root: Path) -> Path | None:
    """If source.json is missing, copy full WLASL_v0.3.json -> source.json (once)."""
    sk = _start_kit(root)
    src = sk / "WLASL_v0.3.source.json"
    full = sk / "WLASL_v0.3.json"
    if src.is_file():
        return None
    if not full.is_file():
        return None
    try:
        data = json.loads(full.read_text(encoding="utf-8"))
        n = sum(len(c.get("instances") or []) for c in data)
    except Exception:
        n = 0
    if n < 15000:
        print(
            f"[prune] Skip creating source.json: {full} has only ~{n} instances "
            "(looks already pruned). Restore full WLASL_v0.3.json from the official repo, then rerun.",
            file=sys.stderr,
        )
        return None
    shutil.copy2(full, src)
    print(f"[prune] Copied full metadata -> {src} (for download_wlasl_missing.py)")
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("D:/capstone_data/wlasl"))
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON (default: start_kit/WLASL_v0.3.on_disk.json)",
    )
    ap.add_argument(
        "--replace-original",
        action="store_true",
        help="Also write pruned data to WLASL_v0.3.json (training). Creates source.json once from full JSON.",
    )
    args = ap.parse_args()
    root = args.root
    sk = _start_kit(root)
    json_input = _resolve_input_json(root)
    hf_data = root / "huggingface" / "data"
    extra = root / "extra_videos"
    out = args.out or (sk / "WLASL_v0.3.on_disk.json")
    target_train = sk / "WLASL_v0.3.json"

    if not json_input.is_file():
        print(f"Missing input JSON: {json_input}", file=sys.stderr)
        return 1

    if args.replace_original:
        _ensure_source_copy(root)
        # After ensure, input should prefer source for pruning full list
        json_input = _resolve_input_json(root)

    if not hf_data.is_dir():
        print(f"Missing video dir: {hf_data}", file=sys.stderr)
        return 1

    on_disk = _stems_on_disk(hf_data, extra)
    with open(json_input, encoding="utf-8") as f:
        classes = json.load(f)

    kept_classes: list[dict] = []
    n_in = 0
    n_out = 0
    for c in classes:
        inst_old = c.get("instances", []) or []
        n_in += len(inst_old)
        inst_new = [x for x in inst_old if str(x.get("video_id", "")).strip() in on_disk]
        n_out += len(inst_new)
        if inst_new:
            nc = dict(c)
            nc["instances"] = inst_new
            kept_classes.append(nc)

    payload = json.dumps(kept_classes, ensure_ascii=False, indent=2) + "\n"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")

    print(f"input_json:     {json_input}")
    print(f"on_disk stems:  {len(on_disk)}")
    print(f"glosses:        {len(classes)} -> {len(kept_classes)} (dropped {len(classes) - len(kept_classes)} empty)")
    print(f"instances:      {n_in} -> {n_out} (dropped {n_in - n_out})")
    print(f"wrote:          {out}")

    if args.replace_original:
        target_train.write_text(payload, encoding="utf-8")
        print(f"wrote (train):  {target_train}")
        print(
            "Download script will use WLASL_v0.3.source.json (if present) so missing URLs can still be retried."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
