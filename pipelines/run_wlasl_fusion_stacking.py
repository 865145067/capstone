from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset  # noqa: E402
from pipelines.run_wlasl_ml_baselines import _extract_feature as _extract_motion_feature  # noqa: E402
from pipelines.run_wlasl_ml_deepfeat import _build_backbone, _extract_video_feature  # noqa: E402
from pipelines.run_wlasl_pose_landmark_cv import _make_video_feature  # noqa: E402


POSE_LANDMARK_IDS = [
    0,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
]
FACE_LANDMARK_IDS = [1, 33, 61, 13, 14, 152, 291, 263]
HAND_SCALE_IDS = [5, 9, 13, 17]
POSE_FOCUS_IDS = [0, 11, 12, 13, 14, 15, 16, 19, 20]
HAND_TIP_IDS = [4, 8, 12, 16, 20]
FINGER_BASE_TIP_PAIRS = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
ADJ_TIP_PAIRS = [(4, 8), (8, 12), (12, 16), (16, 20), (4, 20)]


def _make_model(name: str, seed: int) -> object:
    key = name.strip().lower()
    if key == "lr":
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))])
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=1200,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
            max_features="sqrt",
        )
    if key == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("XGBoost is not available in this environment.")
        return XGBClassifier(
            n_estimators=800,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model: {name}")


def _aligned_predict_proba(model: object, x: np.ndarray, n_classes: int) -> np.ndarray:
    proba = model.predict_proba(x)
    if proba.shape[1] == n_classes:
        return np.asarray(proba, dtype=np.float32)
    out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise RuntimeError("Model does not expose classes_ for aligned probabilities.")
    for src_idx, cls in enumerate(classes):
        out[:, int(cls)] = np.asarray(proba[:, src_idx], dtype=np.float32)
    return out


def _cache_path(cache_root: Path, feature_name: str, video_id: str, sample_frames: int, input_size: int) -> Path:
    return cache_root / feature_name / f"{video_id}_f{sample_frames}_s{input_size}.npy"


def _normalize_pose_points(pts: list[Any] | None) -> np.ndarray:
    dim = len(POSE_LANDMARK_IDS) * 4
    vec = np.zeros((dim,), dtype=np.float32)
    if not pts or len(pts) <= max(POSE_LANDMARK_IDS):
        return vec

    ls = pts[11]
    rs = pts[12]
    cx = float(ls.x + rs.x) * 0.5
    cy = float(ls.y + rs.y) * 0.5
    scale = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    for j, idx in enumerate(POSE_LANDMARK_IDS):
        lm = pts[idx]
        base = j * 4
        vec[base + 0] = float(lm.x - cx) / scale
        vec[base + 1] = float(lm.y - cy) / scale
        vec[base + 2] = float(lm.z) / scale
        vis = getattr(lm, "visibility", None)
        vec[base + 3] = float(vis) if vis is not None else 1.0
    return vec


def _normalize_hand_points(pts: list[Any] | None) -> np.ndarray:
    dim = 21 * 4 + 1
    vec = np.zeros((dim,), dtype=np.float32)
    if not pts or len(pts) < 21:
        return vec

    wrist = pts[0]
    anchors = [pts[idx] for idx in HAND_SCALE_IDS if idx < len(pts)]
    scale = float(np.mean([np.hypot(float(p.x - wrist.x), float(p.y - wrist.y)) for p in anchors])) if anchors else 1.0
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    for j, lm in enumerate(pts[:21]):
        base = j * 4
        vec[base + 0] = float(lm.x - wrist.x) / scale
        vec[base + 1] = float(lm.y - wrist.y) / scale
        vec[base + 2] = float(lm.z) / scale
        vec[base + 3] = 1.0
    vec[-1] = 1.0
    return vec


def _normalize_face_subset(face_pts: list[Any] | None, pose_pts: list[Any] | None) -> np.ndarray:
    dim = len(FACE_LANDMARK_IDS) * 3 + 1
    vec = np.zeros((dim,), dtype=np.float32)
    if not face_pts or len(face_pts) <= max(FACE_LANDMARK_IDS):
        return vec

    if pose_pts and len(pose_pts) > 12:
        ls = pose_pts[11]
        rs = pose_pts[12]
        cx = float(ls.x + rs.x) * 0.5
        cy = float(ls.y + rs.y) * 0.5
        scale = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
    else:
        xs = [float(face_pts[idx].x) for idx in FACE_LANDMARK_IDS]
        ys = [float(face_pts[idx].y) for idx in FACE_LANDMARK_IDS]
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        scale = float(max(max(xs) - min(xs), max(ys) - min(ys)))

    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    for j, idx in enumerate(FACE_LANDMARK_IDS):
        lm = face_pts[idx]
        base = j * 3
        vec[base + 0] = float(lm.x - cx) / scale
        vec[base + 1] = float(lm.y - cy) / scale
        vec[base + 2] = float(lm.z) / scale
    vec[-1] = 1.0
    return vec


def _body_frame(pose_pts: list[Any] | None) -> tuple[float, float, float]:
    if pose_pts and len(pose_pts) > 12:
        ls = pose_pts[11]
        rs = pose_pts[12]
        cx = float(ls.x + rs.x) * 0.5
        cy = float(ls.y + rs.y) * 0.5
        scale = float(np.hypot(ls.x - rs.x, ls.y - rs.y))
        if np.isfinite(scale) and scale >= 1e-4:
            return cx, cy, scale
    return 0.5, 0.5, 1.0


def _safe_xyz(lm: Any) -> tuple[float, float, float]:
    x = float(getattr(lm, "x", 0.0))
    y = float(getattr(lm, "y", 0.0))
    z = float(getattr(lm, "z", 0.0))
    return x, y, z


def _point_dist(a: tuple[float, float, float] | np.ndarray, b: tuple[float, float, float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    return float(np.linalg.norm(aa - bb))


def _pose_focus_vector(pose_pts: list[Any] | None) -> tuple[np.ndarray, tuple[float, float, float]]:
    cx, cy, scale = _body_frame(pose_pts)
    vec = np.zeros((len(POSE_FOCUS_IDS) * 3,), dtype=np.float32)
    if not pose_pts or len(pose_pts) <= max(POSE_FOCUS_IDS):
        return vec, (cx, cy, scale)
    for j, idx in enumerate(POSE_FOCUS_IDS):
        x, y, z = _safe_xyz(pose_pts[idx])
        base = j * 3
        vec[base + 0] = float(x - cx) / scale
        vec[base + 1] = float(y - cy) / scale
        vec[base + 2] = float(z) / scale
    return vec, (cx, cy, scale)


def _mouth_center(face_pts: list[Any] | None) -> tuple[float, float, float] | None:
    if not face_pts or len(face_pts) <= 291:
        return None
    p1 = face_pts[61]
    p2 = face_pts[291]
    return (
        float(p1.x + p2.x) * 0.5,
        float(p1.y + p2.y) * 0.5,
        float(p1.z + p2.z) * 0.5,
    )


def _elbow_angle(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    ba = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    bc = np.asarray(c, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(ba))
    nb = float(np.linalg.norm(bc))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cosv = float(np.clip(np.dot(ba, bc) / (na * nb), -1.0, 1.0))
    return float(np.arccos(cosv))


def _body_reference_points(
    pose_pts: list[Any] | None,
    face_pts: list[Any] | None,
) -> dict[str, tuple[float, float, float] | None]:
    refs: dict[str, tuple[float, float, float] | None] = {
        "nose": None,
        "mouth": _mouth_center(face_pts),
        "left_shoulder": None,
        "right_shoulder": None,
        "left_elbow": None,
        "right_elbow": None,
        "left_wrist": None,
        "right_wrist": None,
    }
    if pose_pts:
        idx_map = {
            "nose": 0,
            "left_shoulder": 11,
            "right_shoulder": 12,
            "left_elbow": 13,
            "right_elbow": 14,
            "left_wrist": 15,
            "right_wrist": 16,
        }
        for key, idx in idx_map.items():
            if len(pose_pts) > idx:
                refs[key] = _safe_xyz(pose_pts[idx])
    return refs


def _hand_focus_features(
    pts: list[Any] | None,
    body_frame: tuple[float, float, float],
    nose_xyz: tuple[float, float, float] | None,
    mouth_xyz: tuple[float, float, float] | None,
) -> tuple[np.ndarray, dict[str, np.ndarray | float | bool]]:
    local_dim = 21 * 3
    summary_dim = 8
    full_dim = local_dim + summary_dim + 2
    out = np.zeros((full_dim,), dtype=np.float32)
    cx, cy, body_scale = body_frame
    summary = {
        "present": False,
        "wrist_global": np.zeros((3,), dtype=np.float32),
        "centroid_global": np.zeros((3,), dtype=np.float32),
        "tip_dists": np.zeros((len(HAND_TIP_IDS),), dtype=np.float32),
    }
    if not pts or len(pts) < 21:
        return out, summary

    wrist = pts[0]
    wx, wy, wz = _safe_xyz(wrist)
    anchors = [pts[idx] for idx in HAND_SCALE_IDS if idx < len(pts)]
    hand_scale = float(np.mean([np.hypot(float(p.x - wx), float(p.y - wy)) for p in anchors])) if anchors else 1.0
    if not np.isfinite(hand_scale) or hand_scale < 1e-4:
        hand_scale = 1.0

    tip_dists = np.zeros((len(HAND_TIP_IDS),), dtype=np.float32)
    coords_global: list[tuple[float, float, float]] = []
    for j, lm in enumerate(pts[:21]):
        x, y, z = _safe_xyz(lm)
        coords_global.append((x, y, z))
        base = j * 3
        out[base + 0] = float(x - wx) / hand_scale
        out[base + 1] = float(y - wy) / hand_scale
        out[base + 2] = float(z - wz) / hand_scale
    for k, idx in enumerate(HAND_TIP_IDS):
        x, y, z = coords_global[idx]
        tip_dists[k] = float(np.linalg.norm(np.array([x - wx, y - wy, z - wz], dtype=np.float32))) / hand_scale

    coords_arr = np.array(coords_global, dtype=np.float32)
    centroid = coords_arr.mean(axis=0)
    wrist_global = np.array([(wx - cx) / body_scale, (wy - cy) / body_scale, wz / body_scale], dtype=np.float32)
    centroid_global = np.array(
        [(float(centroid[0]) - cx) / body_scale, (float(centroid[1]) - cy) / body_scale, float(centroid[2]) / body_scale],
        dtype=np.float32,
    )
    summary_base = local_dim
    out[summary_base : summary_base + 3] = centroid_global
    out[summary_base + 3 : summary_base + 6] = wrist_global
    out[summary_base + 6] = float(tip_dists.mean())
    out[summary_base + 7] = 1.0

    if nose_xyz is not None:
        nx, ny, nz = nose_xyz
        out[summary_base + 8] = float(np.linalg.norm(centroid - np.array([nx, ny, nz], dtype=np.float32))) / body_scale
    if mouth_xyz is not None:
        mx, my, mz = mouth_xyz
        out[summary_base + 9] = float(np.linalg.norm(centroid - np.array([mx, my, mz], dtype=np.float32))) / body_scale

    summary["present"] = True
    summary["wrist_global"] = wrist_global
    summary["centroid_global"] = centroid_global
    summary["tip_dists"] = tip_dists
    return out.astype(np.float32), summary


def _result_to_holisticfocus_vector(result: Any) -> np.ndarray:
    pose_pts = getattr(result, "pose_landmarks", None)
    face_pts = getattr(result, "face_landmarks", None)
    left_pts = getattr(result, "left_hand_landmarks", None)
    right_pts = getattr(result, "right_hand_landmarks", None)

    pose_vec, frame = _pose_focus_vector(pose_pts)
    nose_xyz = _safe_xyz(pose_pts[0]) if pose_pts and len(pose_pts) > 0 else None
    mouth_xyz = _mouth_center(face_pts)
    left_vec, left_meta = _hand_focus_features(left_pts, frame, nose_xyz, mouth_xyz)
    right_vec, right_meta = _hand_focus_features(right_pts, frame, nose_xyz, mouth_xyz)

    rel = np.zeros((3 + 3 + len(HAND_TIP_IDS) + 2,), dtype=np.float32)
    if bool(left_meta["present"]) and bool(right_meta["present"]):
        left_wrist = np.asarray(left_meta["wrist_global"], dtype=np.float32)
        right_wrist = np.asarray(right_meta["wrist_global"], dtype=np.float32)
        left_centroid = np.asarray(left_meta["centroid_global"], dtype=np.float32)
        right_centroid = np.asarray(right_meta["centroid_global"], dtype=np.float32)
        rel[0:3] = left_wrist - right_wrist
        rel[3:6] = left_centroid - right_centroid
        rel[6 : 6 + len(HAND_TIP_IDS)] = np.abs(
            np.asarray(left_meta["tip_dists"], dtype=np.float32) - np.asarray(right_meta["tip_dists"], dtype=np.float32)
        )
        rel[-2] = float(np.linalg.norm(left_wrist - right_wrist))
        rel[-1] = float(np.linalg.norm(left_centroid - right_centroid))

    return np.concatenate([pose_vec, left_vec, right_vec, rel], axis=0).astype(np.float32)


def _hand_focus_features_v2(
    pts: list[Any] | None,
    body_frame: tuple[float, float, float],
    body_refs: dict[str, tuple[float, float, float] | None],
    side: str,
) -> tuple[np.ndarray, dict[str, np.ndarray | float | bool]]:
    local_dim = 21 * 3
    summary_dim = 13
    finger_dir_dim = len(FINGER_BASE_TIP_PAIRS) * 3
    finger_dist_dim = len(ADJ_TIP_PAIRS)
    out = np.zeros((local_dim + summary_dim + finger_dir_dim + finger_dist_dim,), dtype=np.float32)
    cx, cy, body_scale = body_frame
    summary = {
        "present": False,
        "wrist_global": np.zeros((3,), dtype=np.float32),
        "centroid_global": np.zeros((3,), dtype=np.float32),
        "tip_dists": np.zeros((len(HAND_TIP_IDS),), dtype=np.float32),
        "finger_dirs": np.zeros((len(FINGER_BASE_TIP_PAIRS) * 3,), dtype=np.float32),
    }
    if not pts or len(pts) < 21:
        return out, summary

    wrist = pts[0]
    wx, wy, wz = _safe_xyz(wrist)
    anchors = [pts[idx] for idx in HAND_SCALE_IDS if idx < len(pts)]
    hand_scale = float(np.mean([np.hypot(float(p.x - wx), float(p.y - wy)) for p in anchors])) if anchors else 1.0
    if not np.isfinite(hand_scale) or hand_scale < 1e-4:
        hand_scale = 1.0

    coords_global: list[tuple[float, float, float]] = []
    for j, lm in enumerate(pts[:21]):
        x, y, z = _safe_xyz(lm)
        coords_global.append((x, y, z))
        base = j * 3
        out[base + 0] = float(x - wx) / hand_scale
        out[base + 1] = float(y - wy) / hand_scale
        out[base + 2] = float(z - wz) / hand_scale

    coords_arr = np.array(coords_global, dtype=np.float32)
    centroid = coords_arr.mean(axis=0)
    wrist_global = np.array([(wx - cx) / body_scale, (wy - cy) / body_scale, wz / body_scale], dtype=np.float32)
    centroid_global = np.array(
        [(float(centroid[0]) - cx) / body_scale, (float(centroid[1]) - cy) / body_scale, float(centroid[2]) / body_scale],
        dtype=np.float32,
    )

    tip_dists = np.zeros((len(HAND_TIP_IDS),), dtype=np.float32)
    for k, idx in enumerate(HAND_TIP_IDS):
        tip_dists[k] = _point_dist(coords_global[idx], (wx, wy, wz)) / hand_scale

    finger_dirs = np.zeros((finger_dir_dim,), dtype=np.float32)
    for k, (base_idx, tip_idx) in enumerate(FINGER_BASE_TIP_PAIRS):
        bx, by, bz = coords_global[base_idx]
        tx, ty, tz = coords_global[tip_idx]
        finger_dirs[k * 3 + 0] = float(tx - bx) / hand_scale
        finger_dirs[k * 3 + 1] = float(ty - by) / hand_scale
        finger_dirs[k * 3 + 2] = float(tz - bz) / hand_scale

    tip_pair_dists = np.zeros((finger_dist_dim,), dtype=np.float32)
    for k, (i1, i2) in enumerate(ADJ_TIP_PAIRS):
        tip_pair_dists[k] = _point_dist(coords_global[i1], coords_global[i2]) / hand_scale

    summary_base = local_dim
    out[summary_base : summary_base + 3] = centroid_global
    out[summary_base + 3 : summary_base + 6] = wrist_global
    out[summary_base + 6] = float(tip_dists.mean())
    out[summary_base + 7] = float(tip_pair_dists.mean())

    same_shoulder = body_refs.get("left_shoulder" if side == "left" else "right_shoulder")
    same_elbow = body_refs.get("left_elbow" if side == "left" else "right_elbow")
    nose = body_refs.get("nose")
    mouth = body_refs.get("mouth")
    out[summary_base + 8] = _point_dist(centroid, nose) / body_scale if nose is not None else 0.0
    out[summary_base + 9] = _point_dist(centroid, mouth) / body_scale if mouth is not None else 0.0
    out[summary_base + 10] = _point_dist(centroid, same_shoulder) / body_scale if same_shoulder is not None else 0.0
    out[summary_base + 11] = _point_dist(centroid, same_elbow) / body_scale if same_elbow is not None else 0.0
    out[summary_base + 12] = 1.0

    dir_base = summary_base + summary_dim
    out[dir_base : dir_base + finger_dir_dim] = finger_dirs
    out[dir_base + finger_dir_dim : dir_base + finger_dir_dim + finger_dist_dim] = tip_pair_dists

    summary["present"] = True
    summary["wrist_global"] = wrist_global
    summary["centroid_global"] = centroid_global
    summary["tip_dists"] = tip_dists
    summary["finger_dirs"] = finger_dirs
    return out.astype(np.float32), summary


def _result_to_holisticfocusv2_vector(result: Any) -> np.ndarray:
    pose_pts = getattr(result, "pose_landmarks", None)
    face_pts = getattr(result, "face_landmarks", None)
    left_pts = getattr(result, "left_hand_landmarks", None)
    right_pts = getattr(result, "right_hand_landmarks", None)

    pose_vec, frame = _pose_focus_vector(pose_pts)
    body_refs = _body_reference_points(pose_pts, face_pts)
    left_vec, left_meta = _hand_focus_features_v2(left_pts, frame, body_refs, side="left")
    right_vec, right_meta = _hand_focus_features_v2(right_pts, frame, body_refs, side="right")

    rel = np.zeros((3 + 3 + len(HAND_TIP_IDS) + len(FINGER_BASE_TIP_PAIRS) * 3 + 4,), dtype=np.float32)
    offset = 0
    if bool(left_meta["present"]) and bool(right_meta["present"]):
        left_wrist = np.asarray(left_meta["wrist_global"], dtype=np.float32)
        right_wrist = np.asarray(right_meta["wrist_global"], dtype=np.float32)
        left_centroid = np.asarray(left_meta["centroid_global"], dtype=np.float32)
        right_centroid = np.asarray(right_meta["centroid_global"], dtype=np.float32)
        left_tip = np.asarray(left_meta["tip_dists"], dtype=np.float32)
        right_tip = np.asarray(right_meta["tip_dists"], dtype=np.float32)
        left_dir = np.asarray(left_meta["finger_dirs"], dtype=np.float32)
        right_dir = np.asarray(right_meta["finger_dirs"], dtype=np.float32)
        rel[offset : offset + 3] = left_wrist - right_wrist
        offset += 3
        rel[offset : offset + 3] = left_centroid - right_centroid
        offset += 3
        rel[offset : offset + len(HAND_TIP_IDS)] = np.abs(left_tip - right_tip)
        offset += len(HAND_TIP_IDS)
        rel[offset : offset + len(FINGER_BASE_TIP_PAIRS) * 3] = left_dir - right_dir
        offset += len(FINGER_BASE_TIP_PAIRS) * 3
        rel[offset + 0] = float(np.linalg.norm(left_wrist - right_wrist))
        rel[offset + 1] = float(np.linalg.norm(left_centroid - right_centroid))
        rel[offset + 2] = float(np.linalg.norm(left_tip - right_tip))
        rel[offset + 3] = float(np.linalg.norm(left_dir - right_dir))

    elbow_angles = np.zeros((2,), dtype=np.float32)
    left_shoulder = body_refs.get("left_shoulder")
    left_elbow = body_refs.get("left_elbow")
    left_wrist_ref = body_refs.get("left_wrist")
    right_shoulder = body_refs.get("right_shoulder")
    right_elbow = body_refs.get("right_elbow")
    right_wrist_ref = body_refs.get("right_wrist")
    if left_shoulder is not None and left_elbow is not None and left_wrist_ref is not None:
        elbow_angles[0] = _elbow_angle(left_shoulder, left_elbow, left_wrist_ref)
    if right_shoulder is not None and right_elbow is not None and right_wrist_ref is not None:
        elbow_angles[1] = _elbow_angle(right_shoulder, right_elbow, right_wrist_ref)

    return np.concatenate([pose_vec, left_vec, right_vec, rel, elbow_angles], axis=0).astype(np.float32)


def _result_to_pose_vector(result: Any) -> np.ndarray:
    pose_list = getattr(result, "pose_landmarks", None)
    if isinstance(pose_list, list) and pose_list and isinstance(pose_list[0], list):
        pts = pose_list[0]
    else:
        pts = pose_list
    return _normalize_pose_points(pts)


def _result_to_holistic_vector(result: Any) -> np.ndarray:
    pose_pts = getattr(result, "pose_landmarks", None)
    face_pts = getattr(result, "face_landmarks", None)
    left_pts = getattr(result, "left_hand_landmarks", None)
    right_pts = getattr(result, "right_hand_landmarks", None)
    pose_vec = _normalize_pose_points(pose_pts)
    left_vec = _normalize_hand_points(left_pts)
    right_vec = _normalize_hand_points(right_pts)
    face_vec = _normalize_face_subset(face_pts, pose_pts)
    return np.concatenate([pose_vec, left_vec, right_vec, face_vec], axis=0).astype(np.float32)


def _result_to_hand_vector(result: Any) -> np.ndarray:
    slots = [np.zeros((21 * 4 + 2,), dtype=np.float32), np.zeros((21 * 4 + 2,), dtype=np.float32)]
    hand_landmarks = list(getattr(result, "hand_landmarks", []) or [])
    handedness = list(getattr(result, "handedness", []) or [])
    assigned: set[int] = set()

    detections: list[tuple[int | None, float, list[Any]]] = []
    for hand_pts, hand_cat in zip(hand_landmarks, handedness, strict=False):
        cat = hand_cat[0] if hand_cat else None
        cname = str(getattr(cat, "category_name", "")).lower()
        score = float(getattr(cat, "score", 0.0)) if cat is not None else 0.0
        pref_slot = 0 if cname == "left" else 1 if cname == "right" else None
        detections.append((pref_slot, score, hand_pts))

    detections.sort(key=lambda x: float(x[1]), reverse=True)
    for pref_slot, score, hand_pts in detections:
        slot = pref_slot
        if slot is None or slot in assigned:
            wrist_x = float(hand_pts[0].x) if hand_pts else 0.5
            slot = 0 if wrist_x < 0.5 else 1
            if slot in assigned:
                slot = 1 - slot
            if slot in assigned:
                continue
        base = _normalize_hand_points(hand_pts)
        slots[slot][: base.shape[0]] = base
        slots[slot][-1] = float(score)
        assigned.add(slot)

    return np.concatenate(slots, axis=0).astype(np.float32)


def _collect_handcrop_box(result: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    coords: list[tuple[float, float]] = []

    def _append_points(pts: list[Any] | None, ids: list[int] | None = None) -> None:
        if not pts:
            return
        use_pts = pts if ids is None else [pts[idx] for idx in ids if idx < len(pts)]
        for lm in use_pts:
            x = float(getattr(lm, "x", np.nan))
            y = float(getattr(lm, "y", np.nan))
            if np.isfinite(x) and np.isfinite(y):
                coords.append((x, y))

    _append_points(getattr(result, "left_hand_landmarks", None))
    _append_points(getattr(result, "right_hand_landmarks", None))
    _append_points(getattr(result, "pose_landmarks", None), ids=[11, 12, 13, 14, 15, 16, 19, 20, 21, 22])

    if not coords:
        return None

    xs = np.clip(np.array([x for x, _ in coords], dtype=np.float32), 0.0, 1.0)
    ys = np.clip(np.array([y for _, y in coords], dtype=np.float32), 0.0, 1.0)
    x1 = float(xs.min())
    x2 = float(xs.max())
    y1 = float(ys.min())
    y2 = float(ys.max())

    span_x = max(0.12, x2 - x1)
    span_y = max(0.18, y2 - y1)
    box_size = max(span_x * 1.45, span_y * 1.55, 0.34)
    cx = float((x1 + x2) * 0.5)
    cy = float((y1 + y2) * 0.5 - span_y * 0.08)

    half = box_size * 0.5
    x1 = max(0.0, cx - half)
    x2 = min(1.0, cx + half)
    y1 = max(0.0, cy - half * 1.05)
    y2 = min(1.0, cy + half * 0.95)

    px1 = int(np.floor(x1 * width))
    py1 = int(np.floor(y1 * height))
    px2 = int(np.ceil(x2 * width))
    py2 = int(np.ceil(y2 * height))
    if px2 - px1 < 4 or py2 - py1 < 4:
        return None
    return (px1, py1, px2, py2)


def _crop_tensor_to_box(frame: torch.Tensor, box: tuple[int, int, int, int] | None) -> torch.Tensor:
    if box is None:
        return frame
    _, h, w = frame.shape
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(x1 + 1, min(int(x2), w))
    y2 = max(y1 + 1, min(int(y2), h))
    crop = frame[:, y1:y2, x1:x2]
    if crop.numel() == 0:
        return frame
    if crop.shape[-2:] == frame.shape[-2:]:
        return crop
    return F.interpolate(crop.unsqueeze(0), size=frame.shape[-2:], mode="bilinear", align_corners=False).squeeze(0)


@torch.no_grad()
def _encode_deep_frames(sampled: torch.Tensor, backbone: torch.nn.Module) -> np.ndarray:
    x = sampled.to(next(backbone.parameters()).device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - mean) / torch.clamp(std, min=1e-6)
    f = backbone(x)
    if isinstance(f, (tuple, list)):
        f = f[0]
    f = torch.flatten(f, 1)
    return torch.cat([f.mean(0), f.std(0), f.max(0).values], dim=0).cpu().numpy().astype(np.float32)


def _extract_pose_feature(frames: torch.Tensor, landmarker: Any, sample_frames: int) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    seq = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        seq.append(_result_to_pose_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    return _make_video_feature(seq_arr)


def _extract_hand_feature(frames: torch.Tensor, landmarker: Any, sample_frames: int) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    seq = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        seq.append(_result_to_hand_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    return _make_video_feature(seq_arr)


def _extract_holistic_feature(frames: torch.Tensor, landmarker: Any, sample_frames: int) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    seq = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        seq.append(_result_to_holistic_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    return _make_video_feature(seq_arr)


def _extract_holisticfocus_feature(frames: torch.Tensor, landmarker: Any, sample_frames: int) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    seq = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        seq.append(_result_to_holisticfocus_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    return _make_video_feature(seq_arr)


def _make_video_feature_v2(seq: np.ndarray) -> np.ndarray:
    base = _make_video_feature(seq)
    if seq.ndim != 2:
        raise ValueError(f"Expected [T,D] sequence, got {seq.shape}")
    if seq.shape[0] < 2:
        diff = np.zeros_like(seq)
        speed = np.zeros((1,), dtype=np.float32)
    else:
        diff = np.diff(seq, axis=0)
        speed = np.linalg.norm(diff, axis=1).astype(np.float32)
    if diff.shape[0] < 2:
        acc = np.zeros((1, seq.shape[1]), dtype=np.float32)
        accel = np.zeros((1,), dtype=np.float32)
    else:
        acc = np.diff(diff, axis=0)
        accel = np.linalg.norm(acc, axis=1).astype(np.float32)
    extra = [
        acc.mean(axis=0),
        acc.std(axis=0),
        np.array([speed.mean(), speed.std(), speed.max()], dtype=np.float32),
        np.array([accel.mean(), accel.std(), accel.max()], dtype=np.float32),
    ]
    return np.concatenate([base, *extra], axis=0).astype(np.float32)


def _extract_holisticfocusv2_feature(frames: torch.Tensor, landmarker: Any, sample_frames: int) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    seq = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        seq.append(_result_to_holisticfocusv2_vector(result))
    seq_arr = np.stack(seq, axis=0).astype(np.float32)
    return _make_video_feature_v2(seq_arr)


def _extract_handcropdeep_feature(
    frames: torch.Tensor,
    backbone: torch.nn.Module,
    landmarker: Any,
    sample_frames: int,
) -> np.ndarray:
    import mediapipe as mp  # type: ignore

    t = int(frames.shape[0])
    idx = torch.linspace(0, max(0, t - 1), steps=min(sample_frames, t)).long()
    sampled = frames[idx]
    crops: list[torch.Tensor] = []
    for fr in sampled:
        rgb = fr.permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        box = _collect_handcrop_box(result, width=int(rgb.shape[1]), height=int(rgb.shape[0]))
        crops.append(_crop_tensor_to_box(fr, box))
    crop_tensor = torch.stack(crops, dim=0)
    return _encode_deep_frames(crop_tensor, backbone)


def _build_feature_mats(
    ds: WLASLDataset,
    feature_names: list[str],
    sample_frames: int,
    cache_root: Path,
    backbone: torch.nn.Module | None,
    detectors: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    xs: dict[str, list[np.ndarray]] = {name: [] for name in feature_names}
    ys: list[int] = []
    t0 = time.time()
    for i in range(len(ds)):
        sample = ds.samples[i]
        frames_item: dict[str, Any] | None = None
        frames: torch.Tensor | None = None
        video_id = str(sample["video_id"])
        target = int(sample["target"])
        ys.append(target)

        for feature_name in feature_names:
            cpath = _cache_path(cache_root, feature_name, video_id, sample_frames, ds.input_size)
            if cpath.is_file():
                feat = np.load(cpath)
                xs[feature_name].append(feat.astype(np.float32))
                continue

            if frames_item is None:
                frames_item = ds[i]
                frames = frames_item["frames"]
            assert frames is not None

            if feature_name == "deep":
                if backbone is None:
                    raise RuntimeError("Deep feature requested without backbone.")
                feat = _extract_video_feature(frames, backbone, sample_frames=sample_frames)
            elif feature_name == "handcropdeep":
                if backbone is None:
                    raise RuntimeError("Hand-crop deep feature requested without backbone.")
                if "holistic" not in detectors:
                    raise RuntimeError("Hand-crop deep feature requested without holistic landmarker.")
                feat = _extract_handcropdeep_feature(frames, backbone, detectors["holistic"], sample_frames=sample_frames)
            elif feature_name == "holisticfocus":
                if "holistic" not in detectors:
                    raise RuntimeError("Holistic-focus feature requested without holistic landmarker.")
                feat = _extract_holisticfocus_feature(frames, detectors["holistic"], sample_frames=sample_frames)
            elif feature_name == "holisticfocusv2":
                if "holistic" not in detectors:
                    raise RuntimeError("Holistic-focus-v2 feature requested without holistic landmarker.")
                feat = _extract_holisticfocusv2_feature(frames, detectors["holistic"], sample_frames=sample_frames)
            elif feature_name == "motion":
                feat = _extract_motion_feature(frames.cpu().numpy(), sample_frames=sample_frames)
            elif feature_name == "pose":
                if "pose" not in detectors:
                    raise RuntimeError("Pose feature requested without Mediapipe landmarker.")
                feat = _extract_pose_feature(frames, detectors["pose"], sample_frames=sample_frames)
            elif feature_name == "hand":
                if "hand" not in detectors:
                    raise RuntimeError("Hand feature requested without Mediapipe hand landmarker.")
                feat = _extract_hand_feature(frames, detectors["hand"], sample_frames=sample_frames)
            elif feature_name == "holistic":
                if "holistic" not in detectors:
                    raise RuntimeError("Holistic feature requested without Mediapipe holistic landmarker.")
                feat = _extract_holistic_feature(frames, detectors["holistic"], sample_frames=sample_frames)
            else:
                raise ValueError(f"Unsupported feature: {feature_name}")

            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(cpath, feat.astype(np.float32))
            xs[feature_name].append(feat.astype(np.float32))

        if (i + 1) % 25 == 0 or i + 1 == len(ds):
            print(f"[feature] split={ds.split} {i+1}/{len(ds)} elapsed={time.time()-t0:.1f}s", flush=True)

    mats = {name: np.stack(rows, axis=0).astype(np.float32) for name, rows in xs.items()}
    y = np.array(ys, dtype=np.int64)
    return mats, y


def _max_stratified_folds(y: np.ndarray, requested: int) -> int:
    if y.size == 0:
        return 2
    _, counts = np.unique(y, return_counts=True)
    return max(2, min(int(requested), int(counts.min())))


def _concat_features(x_bank: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.concatenate([x_bank[name] for name in names], axis=1)


def _eval_standalone(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    model = _make_model(model_name, seed)
    t0 = time.time()
    model.fit(x_train, y_train)
    pred = model.predict(x_eval)
    proba = _aligned_predict_proba(model, x_eval, n_classes=int(np.max(y_train) + 1))
    return {
        "top1": float(accuracy_score(y_eval, pred)),
        "top5": _topk_acc(proba, y_eval, k=5),
        "seconds": round(time.time() - t0, 2),
    }


def _topk_acc(proba: np.ndarray, y_true: np.ndarray, k: int = 5) -> float:
    kk = min(max(1, int(k)), proba.shape[1])
    topk = np.argpartition(-proba, kth=kk - 1, axis=1)[:, :kk]
    return float((topk == y_true.reshape(-1, 1)).any(axis=1).mean())


def _build_base_specs(feature_names: list[str], model_names: list[str]) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []
    for feature_name in feature_names:
        for model_name in model_names:
            specs.append({"name": f"{feature_name}_{model_name}", "feature": feature_name, "model": model_name})
    return specs


def _oof_stack_eval(
    x_bank_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    x_bank_eval: dict[str, np.ndarray],
    y_eval: np.ndarray,
    specs: list[dict[str, str]],
    folds: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_classes = int(np.max(y_train) + 1)
    n_folds = _max_stratified_folds(y_train, folds)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    meta_parts_train: list[np.ndarray] = []
    meta_parts_eval: list[np.ndarray] = []
    base_rows: list[dict[str, Any]] = []

    for spec_idx, spec in enumerate(specs):
        x_train = x_bank_train[spec["feature"]]
        x_eval = x_bank_eval[spec["feature"]]
        oof = np.zeros((x_train.shape[0], n_classes), dtype=np.float32)
        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(x_train, y_train), start=1):
            model = _make_model(spec["model"], seed + spec_idx * 101 + fold_idx)
            model.fit(x_train[tr_idx], y_train[tr_idx])
            oof[va_idx] = _aligned_predict_proba(model, x_train[va_idx], n_classes=n_classes)

        full_model = _make_model(spec["model"], seed + spec_idx * 101 + 999)
        full_model.fit(x_train, y_train)
        eval_proba = _aligned_predict_proba(full_model, x_eval, n_classes=n_classes)
        eval_pred = np.argmax(eval_proba, axis=1)
        base_rows.append(
            {
                "name": spec["name"],
                "feature": spec["feature"],
                "model": spec["model"],
                "top1": float(accuracy_score(y_eval, eval_pred)),
                "top5": _topk_acc(eval_proba, y_eval, k=5),
            }
        )
        meta_parts_train.append(oof)
        meta_parts_eval.append(eval_proba)

    meta_x_train = np.concatenate(meta_parts_train, axis=1)
    meta_x_eval = np.concatenate(meta_parts_eval, axis=1)
    meta_model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=6000))])
    meta_model.fit(meta_x_train, y_train)
    meta_pred = meta_model.predict(meta_x_eval)
    meta_proba = _aligned_predict_proba(meta_model, meta_x_eval, n_classes=n_classes)
    stack_row = {
        "name": "oof_stacking_lr",
        "top1": float(accuracy_score(y_eval, meta_pred)),
        "top5": _topk_acc(meta_proba, y_eval, k=5),
        "base_models": [spec["name"] for spec in specs],
        "meta_dim": int(meta_x_train.shape[1]),
        "folds": int(n_folds),
    }
    return stack_row, sorted(base_rows, key=lambda r: float(r["top1"]), reverse=True)


def _load_datasets(args: argparse.Namespace) -> tuple[WLASLDataset, WLASLDataset, WLASLDataset]:
    if args.json_path:
        os.environ["WLASL_JSON"] = args.json_path

    common = dict(
        data_root=args.data_root,
        top_k=args.top_k_classes,
        return_frames=True,
        sequence_length=args.sequence_length,
        input_size=args.input_size,
        augment=False,
    )
    train_ds = WLASLDataset(split="train", max_samples=args.max_train_samples, **common)
    val_ds = WLASLDataset(split="val", max_samples=args.max_val_samples, **common)
    test_ds = WLASLDataset(split="test", max_samples=args.max_test_samples, **common)

    if train_ds.label_to_idx != val_ds.label_to_idx or train_ds.label_to_idx != test_ds.label_to_idx:
        raise RuntimeError("Label mapping mismatch across splits.")
    return train_ds, val_ds, test_ds


def main() -> None:
    ap = argparse.ArgumentParser(description="WLASL feature fusion + OOF stacking benchmark.")
    ap.add_argument("--data-root", default="D:/capstone_data/wlasl")
    ap.add_argument("--json-path", default="")
    ap.add_argument("--top-k-classes", type=int, default=20)
    ap.add_argument("--sequence-length", type=int, default=16)
    ap.add_argument("--input-size", type=int, default=160)
    ap.add_argument("--sample-frames", type=int, default=12)
    ap.add_argument("--feature-names", nargs="+", default=["deep", "motion", "pose"])
    ap.add_argument("--base-models", nargs="+", default=["lr", "rf"])
    ap.add_argument("--stacking-folds", type=int, default=5)
    ap.add_argument("--max-train-samples", type=int, default=5000)
    ap.add_argument("--max-val-samples", type=int, default=1200)
    ap.add_argument("--max-test-samples", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default="wlasl_fusion_stacking")
    args = ap.parse_args()

    feature_names = [str(x).strip().lower() for x in args.feature_names if str(x).strip()]
    base_models = [str(x).strip().lower() for x in args.base_models if str(x).strip()]
    if not feature_names:
        raise ValueError("Need at least one feature.")

    report_dir = _ROOT / "artifacts" / "reports" / "gesture"
    cache_root = _ROOT / "artifacts" / "cache" / "gesture" / "wlasl_fusion_features"
    report_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"{args.run_name}.json"

    train_ds, val_ds, test_ds = _load_datasets(args)
    labels = [train_ds.idx_to_label[i] for i in range(len(train_ds.idx_to_label))]
    print(
        f"[data] classes={len(labels)} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"features={feature_names} base_models={base_models}",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = None
    if any(name in feature_names for name in ["deep", "handcropdeep"]):
        backbone, feat_dim = _build_backbone(device)
        print(f"[model] resnet18 feature_dim={feat_dim} device={device}", flush=True)

    detector_ctxs: dict[str, Any] = {}
    detectors: dict[str, Any] = {}
    if any(name in feature_names for name in ["pose", "hand", "holistic", "holisticfocus", "holisticfocusv2", "handcropdeep"]):
        import mediapipe as mp  # type: ignore

        if "pose" in feature_names:
            asset_path = _ROOT / "artifacts" / "models" / "mediapipe" / "pose_landmarker_full.task"
            if not asset_path.is_file():
                raise FileNotFoundError(f"Mediapipe pose model not found: {asset_path}")
            base_options = mp.tasks.BaseOptions(model_asset_path=str(asset_path))
            options = mp.tasks.vision.PoseLandmarkerOptions(base_options=base_options, output_segmentation_masks=False)
            detector_ctxs["pose"] = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            detectors["pose"] = detector_ctxs["pose"].__enter__()

        if "hand" in feature_names:
            asset_path = _ROOT / "artifacts" / "models" / "mediapipe" / "hand_landmarker.task"
            if not asset_path.is_file():
                raise FileNotFoundError(f"Mediapipe hand model not found: {asset_path}")
            base_options = mp.tasks.BaseOptions(model_asset_path=str(asset_path))
            options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
            detector_ctxs["hand"] = mp.tasks.vision.HandLandmarker.create_from_options(options)
            detectors["hand"] = detector_ctxs["hand"].__enter__()

        if any(name in feature_names for name in ["holistic", "holisticfocus", "holisticfocusv2", "handcropdeep"]):
            asset_path = _ROOT / "artifacts" / "models" / "mediapipe" / "holistic_landmarker.task"
            if not asset_path.is_file():
                raise FileNotFoundError(f"Mediapipe holistic model not found: {asset_path}")
            base_options = mp.tasks.BaseOptions(model_asset_path=str(asset_path))
            options = mp.tasks.vision.HolisticLandmarkerOptions(base_options=base_options)
            detector_ctxs["holistic"] = mp.tasks.vision.HolisticLandmarker.create_from_options(options)
            detectors["holistic"] = detector_ctxs["holistic"].__enter__()

    try:
        x_train_bank, y_train = _build_feature_mats(
            ds=train_ds,
            feature_names=feature_names,
            sample_frames=args.sample_frames,
            cache_root=cache_root,
            backbone=backbone,
            detectors=detectors,
        )
        x_val_bank, y_val = _build_feature_mats(
            ds=val_ds,
            feature_names=feature_names,
            sample_frames=args.sample_frames,
            cache_root=cache_root,
            backbone=backbone,
            detectors=detectors,
        )
        x_test_bank, y_test = _build_feature_mats(
            ds=test_ds,
            feature_names=feature_names,
            sample_frames=args.sample_frames,
            cache_root=cache_root,
            backbone=backbone,
            detectors=detectors,
        )
    finally:
        for ctx in detector_ctxs.values():
            ctx.__exit__(None, None, None)

    standalone_val_rows: list[dict[str, Any]] = []
    standalone_test_rows: list[dict[str, Any]] = []
    for feature_name in feature_names:
        for model_name in base_models:
            val_row = _eval_standalone(x_train_bank[feature_name], y_train, x_val_bank[feature_name], y_val, model_name, args.seed)
            val_row.update({"name": f"{feature_name}_{model_name}", "feature": feature_name, "model": model_name, "split": "val"})
            standalone_val_rows.append(val_row)
            print(f"[val] {val_row['name']} top1={val_row['top1']:.4f} top5={val_row['top5']:.4f}", flush=True)

    if len(feature_names) >= 2:
        fusion_names = feature_names[:]
        x_train_fused = _concat_features(x_train_bank, fusion_names)
        x_val_fused = _concat_features(x_val_bank, fusion_names)
        fusion_val = _eval_standalone(x_train_fused, y_train, x_val_fused, y_val, "lr", args.seed)
        fusion_val.update({"name": f"{'+'.join(fusion_names)}_lr", "feature": "+".join(fusion_names), "model": "lr", "split": "val"})
        standalone_val_rows.append(fusion_val)
        print(f"[val] {fusion_val['name']} top1={fusion_val['top1']:.4f} top5={fusion_val['top5']:.4f}", flush=True)

    specs = _build_base_specs(feature_names, base_models)
    stack_val, stack_val_base_rows = _oof_stack_eval(
        x_bank_train=x_train_bank,
        y_train=y_train,
        x_bank_eval=x_val_bank,
        y_eval=y_val,
        specs=specs,
        folds=args.stacking_folds,
        seed=args.seed,
    )
    print(f"[val] {stack_val['name']} top1={stack_val['top1']:.4f} top5={stack_val['top5']:.4f}", flush=True)

    x_trainval_bank = {name: np.concatenate([x_train_bank[name], x_val_bank[name]], axis=0) for name in feature_names}
    y_trainval = np.concatenate([y_train, y_val], axis=0)
    for feature_name in feature_names:
        for model_name in base_models:
            test_row = _eval_standalone(
                x_trainval_bank[feature_name],
                y_trainval,
                x_test_bank[feature_name],
                y_test,
                model_name,
                args.seed,
            )
            test_row.update({"name": f"{feature_name}_{model_name}", "feature": feature_name, "model": model_name, "split": "test"})
            standalone_test_rows.append(test_row)
            print(f"[test] {test_row['name']} top1={test_row['top1']:.4f} top5={test_row['top5']:.4f}", flush=True)

    if len(feature_names) >= 2:
        x_trainval_fused = _concat_features(x_trainval_bank, feature_names)
        x_test_fused = _concat_features(x_test_bank, feature_names)
        fusion_test = _eval_standalone(x_trainval_fused, y_trainval, x_test_fused, y_test, "lr", args.seed)
        fusion_test.update({"name": f"{'+'.join(feature_names)}_lr", "feature": "+".join(feature_names), "model": "lr", "split": "test"})
        standalone_test_rows.append(fusion_test)
        print(f"[test] {fusion_test['name']} top1={fusion_test['top1']:.4f} top5={fusion_test['top5']:.4f}", flush=True)

    stack_test, stack_test_base_rows = _oof_stack_eval(
        x_bank_train=x_trainval_bank,
        y_train=y_trainval,
        x_bank_eval=x_test_bank,
        y_eval=y_test,
        specs=specs,
        folds=args.stacking_folds,
        seed=args.seed,
    )
    print(f"[test] {stack_test['name']} top1={stack_test['top1']:.4f} top5={stack_test['top5']:.4f}", flush=True)

    out = {
        "run_name": args.run_name,
        "data_root": str(args.data_root),
        "json_path": str(args.json_path) if args.json_path else os.environ.get("WLASL_JSON", ""),
        "top_k_classes": int(args.top_k_classes),
        "sequence_length": int(args.sequence_length),
        "input_size": int(args.input_size),
        "sample_frames": int(args.sample_frames),
        "feature_names": feature_names,
        "base_models": base_models,
        "labels": labels,
        "counts": {
            "train": int(len(train_ds)),
            "val": int(len(val_ds)),
            "test": int(len(test_ds)),
        },
        "feature_dims": {name: int(x_train_bank[name].shape[1]) for name in feature_names},
        "val_standalone": sorted(standalone_val_rows, key=lambda r: float(r["top1"]), reverse=True),
        "val_stack": stack_val,
        "val_stack_base": stack_val_base_rows,
        "test_standalone": sorted(standalone_test_rows, key=lambda r: float(r["top1"]), reverse=True),
        "test_stack": stack_test,
        "test_stack_base": stack_test_base_rows,
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[report] {out_path}")


if __name__ == "__main__":
    main()
