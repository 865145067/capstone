"""Plan B: short webcam / upload clip → G2T (manifest if id known, else neural if features+checkpoint exist)."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import yaml

from services.gesture_service import GestureService
from services.ssvp_g2t_service import SsvpG2tService, load_ssvp_g2t_settings

_PROJECT = Path(__file__).resolve().parents[1]
_WEBCAM_G2T_CFG = _PROJECT / "configs" / "webcam_g2t.yaml"


def _load_webcam_g2t_cfg() -> dict:
    if not _WEBCAM_G2T_CFG.is_file():
        return {}
    with open(_WEBCAM_G2T_CFG, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def process_webcam_recording(
    source_path: str | None,
    *,
    gesture_backend: str | None = None,
    top_k: int = 5,
) -> tuple[str, str]:
    if not source_path or not str(source_path).strip():
        return "", "No video path."
    src = Path(source_path)
    if not src.is_file():
        return "", f"Not a file: {source_path}"

    fd, tmp = tempfile.mkstemp(suffix=".mp4", prefix="capstone_webcam_")
    os.close(fd)
    dest = Path(tmp)
    try:
        shutil.copyfile(src, dest)
    except OSError as e:
        dest.unlink(missing_ok=True)
        return "", f"Could not copy upload to temp: {e}"

    g2t = SsvpG2tService()
    cfg = load_ssvp_g2t_settings()
    ckpt = cfg.get("translation_checkpoint")
    feat = g2t.resolve_feature_path(str(dest))

    lines = [f"Temp copy (auto-cleaned by OS later): {dest}"]
    backend = str(gesture_backend or "").strip().lower()

    if backend:
        try:
            gs = GestureService()
            top1, cands = gs.recognize_with_top_k(str(dest), top_k=max(1, int(top_k)), backend_override=backend)
            lines.append(f"Requested backend: {backend}")
            if gs.last_meta_line():
                lines.append(gs.last_meta_line())
            lines.append(f"Top-{max(1, int(top_k))}: {', '.join(cands[: max(1, int(top_k))])}")
            return top1, "\n".join(lines)
        except Exception as e:
            lines.append(f"Requested backend '{backend}' failed: {e}")

    if ckpt and Path(str(ckpt)).is_file() and feat is not None and feat.is_file():
        text, meta = g2t.translate_wsl(str(dest))
        lines.append(meta)
        return text, "\n".join(lines)

    text, meta = g2t.translate_manifest(str(dest))
    if "Unknown" not in text and "not in demo" not in text:
        lines.append(meta)
        return text, "\n".join(lines)

    wcfg = _load_webcam_g2t_cfg()
    islr_enabled = bool(wcfg.get("enabled"))
    ckpt_raw = wcfg.get("islr_checkpoint")
    if islr_enabled and ckpt_raw and Path(str(ckpt_raw)).is_file():
        try:
            mname = str(wcfg.get("islr_model_name", "cnn_lstm")).strip().lower()
            topk = int(wcfg.get("islr_top_k", 5))
            gs = GestureService(
                checkpoint_path=str(ckpt_raw),
                model_name=mname,
                inference_mode="model",
                skip_g2t_backend=True,
            )
            top1, cands = gs.recognize_with_top_k(str(dest), top_k=topk)
            lines.append("ISLR (trained model, gloss — not full English):")
            lines.append(gs.last_meta_line() or "")
            cand_str = ", ".join(cands[:topk])
            return (
                f"[ISLR] Top-1 gloss: **{top1}**\nTop-{topk}: {cand_str}\n\n"
                "(This is WLASL/ASL-style **sign word id**, not a sentence translation. "
                "For English sentences use SSVP manifest + features + translation checkpoint.)",
                "\n".join(lines),
            )
        except Exception as e:
            lines.append(f"ISLR fallback failed: {e}")

    lines.append(
        "No neural G2T run: need `translation_checkpoint` + matching `.pt` under `features_root`, "
        "or a video whose **filename (stem)** exists in `manifest_tsv` (webcam temp names usually **won't** match).\n"
        "Optional: set `enabled: true` + `islr_checkpoint` in `configs/webcam_g2t.yaml` for gloss recognition.\n"
        "GPU: `prefer_gpu_wsl: true` in `configs/ssvp_g2t_config.yaml`."
    )
    return (
        "(no English output — see notes)\n\n"
        "Tip: rename upload to match a dataset clip id, or extract features for that id first; "
        "or train ISLR (see docs/DATASETS_AND_TRAINING.md).",
        "\n".join(lines),
    )
