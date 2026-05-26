from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from models.generation.pose_renderer import render_pose_sequence
from models.generation.postprocess import smooth_pose_sequence
from models.generation.text_to_pose import TextToPoseModel
from services.t2g_lexicon_backend import synthesize_from_lexicon
from services.t2g_multiretrieve_service import multiretrieve_concat
from services.t2g_retrieval_service import T2GRetrievalIndex, t2g_query_word_count

_ROOT = Path(__file__).resolve().parents[1]
_CFG_PATH = _ROOT / "configs" / "generation_config.yaml"


class GenerationService:
    def __init__(self) -> None:
        cfg = self._load_cfg()
        self._cfg = cfg
        self._last_t2g_detail = ""
        self._model = TextToPoseModel(
            checkpoint_path=cfg.get("checkpoint_path"),
            device=str(cfg.get("device", "cpu")).lower().replace("auto", "cpu"),
        )

    def last_t2g_detail(self) -> str:
        return self._last_t2g_detail

    def _load_cfg(self) -> dict:
        if not _CFG_PATH.is_file():
            return {}
        with open(_CFG_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def text_to_gesture_animation(self, text: str, backend_override: str | None = None) -> str:
        safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text[:24]).strip("_") or "text"
        out_dir = _ROOT / "artifacts" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)

        backend = (backend_override or self._cfg.get("t2g_backend", "text_to_pose_baseline") or "").strip().lower()
        self._last_t2g_detail = ""

        if backend == "llm_multiretrieve_dm70":
            manifest = Path(
                str(
                    self._cfg.get(
                        "t2g_retrieval_manifest",
                        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv",
                    )
                )
            )
            vroot = Path(
                str(
                    self._cfg.get(
                        "t2g_retrieval_videos_root",
                        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos",
                    )
                )
            )
            try:
                min_score = float(self._cfg.get("t2g_retrieval_min_score", 0.28))
            except (TypeError, ValueError):
                min_score = 0.28
            use_llm = bool(self._cfg.get("t2g_llm_split", True))
            out_mp4 = out_dir / f"{safe_name}_llm_concat.mp4"
            wm_raw = self._cfg.get("t2g_word_manifest")
            wm_p = Path(str(wm_raw)) if wm_raw else None
            wv_raw = self._cfg.get("t2g_word_videos_root")
            try:
                w_max = int(self._cfg.get("t2g_word_max_query_words", 2))
            except (TypeError, ValueError):
                w_max = 2
            try:
                w_min_sc = float(self._cfg.get("t2g_word_min_score", 0.15))
            except (TypeError, ValueError):
                w_min_sc = 0.15
            path, detail = multiretrieve_concat(
                text,
                manifest,
                vroot,
                out_mp4,
                min_score=min_score,
                use_llm_split=use_llm,
                word_manifest=wm_p if wm_p and wm_p.is_file() else None,
                word_videos_root=Path(str(wv_raw)) if wv_raw else None,
                word_max_query_words=w_max,
                word_min_score=w_min_sc,
            )
            self._last_t2g_detail = detail
            return path

        if backend == "text_to_pose_preview":
            import numpy as np

            result = self._model.generate(text)
            poses = result.get("poses") or []
            if not poses:
                t, d = 120, 75
                arr = np.zeros((t, d), dtype=np.float32)
                arr[:, 0] = np.sin(np.linspace(0, 6 * np.pi, t))
                arr[:, 1] = np.cos(np.linspace(0, 6 * np.pi, t))
                poses = arr.tolist()
            poses = smooth_pose_sequence(poses)
            pose_path = out_dir / f"{safe_name}_poses.npy"
            np.save(pose_path, np.asarray(poses, dtype=np.float32))
            video_path = out_dir / f"{safe_name}_pose_preview.mp4"
            self._last_t2g_detail = (
                "Text→pose **preview**: skeleton-style motion is driven by the small MLP in `TextToPoseModel` "
                "when a checkpoint exists; otherwise a sinusoid demo trajectory is shown. "
                "This is NOT a realistic sign-language video — use retrieval modes for real RGB clips."
            )
            return render_pose_sequence(poses, str(video_path))

        if backend == "retrieval_dm70":
            manifest = Path(
                str(
                    self._cfg.get(
                        "t2g_retrieval_manifest",
                        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv",
                    )
                )
            )
            vroot = Path(
                str(
                    self._cfg.get(
                        "t2g_retrieval_videos_root",
                        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips/videos",
                    )
                )
            )
            try:
                min_score = float(self._cfg.get("t2g_retrieval_min_score", 0.28))
            except (TypeError, ValueError):
                min_score = 0.28
            wm_raw = self._cfg.get("t2g_word_manifest")
            wm_p = Path(str(wm_raw)) if wm_raw else None
            if wm_p and wm_p.is_file():
                try:
                    w_max = int(self._cfg.get("t2g_word_max_query_words", 2))
                except (TypeError, ValueError):
                    w_max = 2
                try:
                    w_min_sc = float(self._cfg.get("t2g_word_min_score", 0.15))
                except (TypeError, ValueError):
                    w_min_sc = 0.15
                wv_raw = self._cfg.get("t2g_word_videos_root")
                widx_root = Path(str(wv_raw)) if wv_raw else vroot
                if t2g_query_word_count(text) <= w_max:
                    widx = T2GRetrievalIndex(wm_p, widx_root)
                    wres = widx.find_best(text.strip(), min_score=w_min_sc)
                    if wres is not None:
                        self._last_t2g_detail = (
                            f"Word-level manifest (t2g_word_manifest): score={wres.score:.3f}\n"
                            f"Matched caption: {wres.caption}\nSource file: {wres.video_path.name}"
                        )
                        return str(wres.video_path)
            idx = T2GRetrievalIndex(manifest, vroot)
            res = idx.find_best(text, min_score=min_score)
            if res is None:
                raise RuntimeError(
                    "No dataset clip matched your text (score below threshold or file missing). "
                    "Try phrases similar to DailyMoth English captions (e.g. news-style sentences), "
                    "or check t2g_retrieval_manifest / t2g_retrieval_videos_root in generation_config.yaml."
                )
            self._last_t2g_detail = (
                f"Match score: {res.score:.3f} (retrieval vs dataset captions)\n"
                f"Matched caption: {res.caption}\n"
                f"Source file: {res.video_path.name}"
            )
            return str(res.video_path)

        if backend == "lexicon_video":
            clips_root = Path(str(self._cfg.get("t2g_clips_root", _ROOT / "data" / "t2g_clips")))
            lexicon_json = Path(str(self._cfg.get("t2g_lexicon_json", _ROOT / "configs" / "t2g_lexicon.sample.json")))
            video_path = out_dir / f"{safe_name}_lexicon.mp4"
            built_path, meta = synthesize_from_lexicon(
                text=text,
                lexicon_json=lexicon_json,
                clips_root=clips_root,
                out_path=video_path,
            )
            meta_path = out_dir / f"{safe_name}_lexicon.meta.json"
            import json

            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            return built_path

        result = self._model.generate(text)
        poses = smooth_pose_sequence(result.get("poses", []))
        pose_path = out_dir / f"{safe_name}_poses.npy"
        np.save(pose_path, np.asarray(poses, dtype=np.float32))

        # Keep rendering as a pluggable hook; current renderer can be upgraded independently.
        video_path = out_dir / f"{safe_name}_animation.mp4"
        return render_pose_sequence(poses, str(video_path))
