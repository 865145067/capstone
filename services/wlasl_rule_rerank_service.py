from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from datasets.wlasl_dataset import WLASLDataset
from pipelines.run_wlasl_fusion_stacking import (
    _extract_holisticfocus_feature,
    _extract_holisticfocusv2_feature,
)
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature
from pipelines.tune_wlasl_holistic_models import _cache_path
from preprocess.video_preprocess import read_video_tensor

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_GESTURE_CFG = _PROJECT_ROOT / "configs" / "gesture_config.yaml"


class WlaslRuleRerankService:
    _READY = False
    _READY_LOCK = threading.Lock()
    _LABELS: list[str] = []
    _LABEL_TO_IDX: dict[str, int] = {}
    _MODELS: dict[str, tuple[str, object]] = {}
    _SETTINGS: dict[str, Any] = {}
    _BACKBONE: torch.nn.Module | None = None
    _HOLISTIC_CTX: Any | None = None
    _HOLISTIC_DETECTOR: Any | None = None

    def __init__(self) -> None:
        self._cfg = self._load_yaml(_GESTURE_CFG)
        self._last_meta = ""

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def last_meta_line(self) -> str:
        return self._last_meta

    def _settings(self) -> dict[str, Any]:
        class_filter = self._cfg.get("wlasl_rule_class_filter", ["thin", "cool", "cousin", "bed", "later", "apple"])
        if not isinstance(class_filter, list):
            class_filter = ["thin", "cool", "cousin", "bed", "later", "apple"]
        return {
            "data_root": str(self._cfg.get("wlasl_data_root", "D:/capstone_data/wlasl")),
            "json_path": str(
                Path(str(self._cfg.get("wlasl_data_root", "D:/capstone_data/wlasl")))
                / str(
                    self._cfg.get(
                        "wlasl_rule_json",
                        self._cfg.get("wlasl_json", "wlasl_repo/start_kit/WLASL_v0.3.json"),
                    )
                )
            ),
            "top_k_classes": int(self._cfg.get("wlasl_rule_top_k_classes", 30)),
            "input_size": int(self._cfg.get("wlasl_rule_input_size", 160)),
            "sequence_length": int(self._cfg.get("wlasl_rule_sequence_length", 16)),
            "sample_frames": int(self._cfg.get("wlasl_rule_sample_frames", 12)),
            "target_model": str(self._cfg.get("wlasl_rule_target_model", "lr")).strip().lower(),
            "margin_max": float(self._cfg.get("wlasl_rule_margin_max", 0.04)),
            "target_conf_min": float(self._cfg.get("wlasl_rule_target_conf_min", 0.35)),
            "topk_gate": int(self._cfg.get("wlasl_rule_topk_gate", 3)),
            "require_alt_agree": bool(self._cfg.get("wlasl_rule_require_alt_agree", True)),
            "class_filter_labels": [str(x).strip() for x in class_filter if str(x).strip()],
        }

    @staticmethod
    def _load_split(ds: WLASLDataset, feature_spec: str, sample_frames: int) -> tuple[np.ndarray, np.ndarray]:
        parts = [x.strip() for x in str(feature_spec).split("+") if x.strip()]
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for row in ds.samples:
            mats: list[np.ndarray] = []
            video_id = str(row["video_id"])
            for part in parts:
                path = _cache_path(part, video_id, sample_frames, ds.input_size)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing cached feature: {path}")
                mats.append(np.load(path).astype(np.float32))
            xs.append(np.concatenate(mats, axis=0))
            ys.append(int(row["target"]))
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    @staticmethod
    def _model_defs(seed: int) -> dict[str, tuple[str, object]]:
        return {
            "main": (
                "holisticfocusv2",
                RandomForestClassifier(
                    n_estimators=1200,
                    random_state=seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                ),
            ),
            "alt1": (
                "deep+holisticfocusv2",
                RandomForestClassifier(
                    n_estimators=1600,
                    random_state=seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    min_samples_leaf=2,
                    bootstrap=False,
                ),
            ),
            "alt2": (
                "deep+holisticfocusv2+holisticfocus",
                RandomForestClassifier(
                    n_estimators=1600,
                    random_state=seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    min_samples_leaf=2,
                    bootstrap=False,
                ),
            ),
            "lr": (
                "holisticfocusv2",
                Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))]),
            ),
            "old": (
                "holisticfocus",
                RandomForestClassifier(
                    n_estimators=1600,
                    random_state=seed,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    max_features="sqrt",
                    min_samples_leaf=2,
                    bootstrap=False,
                ),
            ),
        }

    @classmethod
    def _ensure_resources(cls, settings: dict[str, Any]) -> None:
        if cls._BACKBONE is not None and cls._HOLISTIC_DETECTOR is not None:
            return
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls._BACKBONE, _ = _build_backbone(device)
        import mediapipe as mp  # type: ignore

        asset_path = _PROJECT_ROOT / "artifacts" / "models" / "mediapipe" / "holistic_landmarker.task"
        if not asset_path.is_file():
            raise FileNotFoundError(f"Mediapipe holistic model not found: {asset_path}")
        base_options = mp.tasks.BaseOptions(model_asset_path=str(asset_path))
        options = mp.tasks.vision.HolisticLandmarkerOptions(base_options=base_options)
        cls._HOLISTIC_CTX = mp.tasks.vision.HolisticLandmarker.create_from_options(options)
        cls._HOLISTIC_DETECTOR = cls._HOLISTIC_CTX.__enter__()

    @classmethod
    def _ensure_ready(cls, settings: dict[str, Any]) -> None:
        if cls._READY:
            return
        with cls._READY_LOCK:
            if cls._READY:
                return
            os.environ["WLASL_JSON"] = str(settings["json_path"])
            common = dict(
                data_root=str(settings["data_root"]),
                top_k=int(settings["top_k_classes"]),
                return_frames=False,
                sequence_length=int(settings["sequence_length"]),
                input_size=int(settings["input_size"]),
            )
            train_ds = WLASLDataset(split="train", **common)
            val_ds = WLASLDataset(split="val", **common)
            cls._LABELS = [train_ds.idx_to_label[i] for i in range(len(train_ds.idx_to_label))]
            cls._LABEL_TO_IDX = {label: i for i, label in enumerate(cls._LABELS)}

            model_defs = cls._model_defs(seed=42)
            for name, (spec, model) in model_defs.items():
                x_train, y_train = cls._load_split(train_ds, spec, int(settings["sample_frames"]))
                x_val, y_val = cls._load_split(val_ds, spec, int(settings["sample_frames"]))
                x_trainval = np.concatenate([x_train, x_val], axis=0)
                y_trainval = np.concatenate([y_train, y_val], axis=0)
                model.fit(x_trainval, y_trainval)
            cls._MODELS = model_defs
            cls._SETTINGS = settings.copy()
            cls._SETTINGS["class_filter"] = [
                cls._LABEL_TO_IDX[label]
                for label in settings["class_filter_labels"]
                if label in cls._LABEL_TO_IDX
            ]
            cls._ensure_resources(settings)
            cls._READY = True

    @classmethod
    def _extract_feature_bank(cls, source_path: str) -> dict[str, np.ndarray]:
        if cls._BACKBONE is None or cls._HOLISTIC_DETECTOR is None:
            raise RuntimeError("Inference resources are not initialized.")
        frames = read_video_tensor(
            source_path,
            sequence_length=int(cls._SETTINGS["sequence_length"]),
            input_size=int(cls._SETTINGS["input_size"]),
        )
        bank = {
            "deep": _extract_video_feature(frames, cls._BACKBONE, sample_frames=int(cls._SETTINGS["sample_frames"])),
            "holisticfocus": _extract_holisticfocus_feature(
                frames, cls._HOLISTIC_DETECTOR, sample_frames=int(cls._SETTINGS["sample_frames"])
            ),
            "holisticfocusv2": _extract_holisticfocusv2_feature(
                frames, cls._HOLISTIC_DETECTOR, sample_frames=int(cls._SETTINGS["sample_frames"])
            ),
        }
        return {k: np.asarray(v, dtype=np.float32) for k, v in bank.items()}

    @classmethod
    def _predict_one(cls, model: object, feature_vec: np.ndarray) -> tuple[int, np.ndarray]:
        x = feature_vec.reshape(1, -1).astype(np.float32)
        proba = np.asarray(model.predict_proba(x), dtype=np.float32)[0]
        pred = int(np.argmax(proba))
        return pred, proba

    @classmethod
    def _apply_rerank(
        cls,
        main_pred: int,
        main_proba: np.ndarray,
        preds: dict[str, int],
        probas: dict[str, np.ndarray],
    ) -> tuple[int, bool]:
        settings = cls._SETTINGS
        topk = max(2, int(settings["topk_gate"]))
        main_top = np.argsort(-main_proba)[:topk]
        margin = float(main_proba[main_top[0]] - main_proba[main_top[1]])
        target_name = str(settings["target_model"])
        target_pred = int(preds[target_name])
        target_conf = float(probas[target_name][target_pred])
        switched = False
        final_pred = int(main_pred)
        if margin <= float(settings["margin_max"]) and target_conf >= float(settings["target_conf_min"]):
            if not bool(settings["require_alt_agree"]) or int(preds["alt1"]) == int(preds["alt2"]):
                if target_pred in set(int(x) for x in main_top):
                    class_filter = set(int(x) for x in settings["class_filter"])
                    if (not class_filter) or (int(main_pred) in class_filter or target_pred in class_filter):
                        final_pred = target_pred
                        switched = final_pred != int(main_pred)
        return final_pred, switched

    @classmethod
    def _candidate_labels(cls, final_pred: int, pred_map: dict[str, int], proba_map: dict[str, np.ndarray], top_k: int) -> list[str]:
        ordered: list[int] = [int(final_pred)]
        main_proba = proba_map["main"]
        ordered.extend(int(x) for x in np.argsort(-main_proba)[: max(3, int(top_k))])
        ordered.extend([int(pred_map["alt1"]), int(pred_map["alt2"]), int(pred_map["lr"]), int(pred_map["old"])])
        uniq: list[int] = []
        for idx in ordered:
            if idx not in uniq:
                uniq.append(idx)
        return [cls._LABELS[idx] for idx in uniq[: max(1, int(top_k))]]

    def predict_top_k(self, source_path: str, top_k: int = 5) -> tuple[str, list[str], str]:
        settings = self._settings()
        self._ensure_ready(settings)
        feature_bank = self._extract_feature_bank(source_path)

        feature_specs = {
            name: [x.strip() for x in spec.split("+") if x.strip()]
            for name, (spec, _model) in self._MODELS.items()
        }
        pred_map: dict[str, int] = {}
        proba_map: dict[str, np.ndarray] = {}
        for name, (_spec, model) in self._MODELS.items():
            parts = feature_specs[name]
            vec = np.concatenate([feature_bank[part] for part in parts], axis=0)
            pred, proba = self._predict_one(model, vec)
            pred_map[name] = pred
            proba_map[name] = proba

        final_pred, switched = self._apply_rerank(pred_map["main"], proba_map["main"], pred_map, proba_map)
        top2 = np.argsort(-proba_map["main"])[:2]
        margin = float(proba_map["main"][top2[0]] - proba_map["main"][top2[1]])
        target_name = str(self._SETTINGS["target_model"])
        target_label = self._LABELS[int(pred_map[target_name])]
        candidates = self._candidate_labels(final_pred, pred_map, proba_map, top_k=top_k)
        final_label = self._LABELS[int(final_pred)]

        meta_lines = [
            "backend=wlasl_rule_rerank",
            f"main={self._LABELS[int(pred_map['main'])]} margin={margin:.4f}",
            f"alt1={self._LABELS[int(pred_map['alt1'])]} alt2={self._LABELS[int(pred_map['alt2'])]}",
            f"target({target_name})={target_label}",
            f"rerank={'yes' if switched else 'no'} final={final_label}",
            f"top_main={', '.join(self._LABELS[int(i)] for i in np.argsort(-proba_map['main'])[:3])}",
        ]
        self._last_meta = " | ".join(meta_lines)
        return final_label, candidates, self._last_meta
