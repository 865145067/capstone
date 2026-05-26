"""
Text -> sign video by **retrieval** from a DailyMoth-style manifest (caption + video path).

This uses the dataset you already have: no generative model, but **real RGB clips** for demo.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", (s or "").lower()))


def _score(query: str, caption: str) -> float:
    q, c = (query or "").strip().lower(), (caption or "").strip().lower()
    if not q or not c:
        return 0.0
    seq = SequenceMatcher(None, q, c).ratio()
    qt, ct = _tokens(q), _tokens(c)
    if not qt:
        return seq * 0.5
    overlap = len(qt & ct) / len(qt)
    return 0.45 * seq + 0.55 * overlap


def t2g_query_word_count(text: str) -> int:
    """Rough English word count for short-query routing (alphanumeric tokens)."""
    t = (text or "").strip().lower()
    if not t:
        return 0
    return len(re.findall(r"[a-z0-9']+", t))


def _resolve_video(videos_root: Path, video_name: str) -> Path:
    name = video_name.strip()
    if not name:
        return Path()
    prefix = Path(name).stem[:5]
    return videos_root / prefix / name


@dataclass
class RetrievalResult:
    video_path: Path
    caption: str
    score: float
    video_name: str


class T2GRetrievalIndex:
    """Loads manifest rows and finds best caption match for a user query.

    TSV columns: ``video_name``, ``duration``, ``caption`` [, ``absolute_mp4_path``].
    If the optional 4th column is set and the file exists, it is used instead of
    DailyMoth-style ``videos_root / prefix / video_name`` (needed for WLASL layouts).
    """

    def __init__(self, manifest_tsv: Path, videos_root: Path) -> None:
        self.manifest_tsv = manifest_tsv
        self.videos_root = Path(videos_root)
        self._rows: list[tuple[str, str, Path | None]] = []

    def load(self) -> None:
        self._rows.clear()
        if not self.manifest_tsv.is_file():
            return
        lines = self.manifest_tsv.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                float(parts[1])
            except ValueError:
                continue
            video_name = parts[0].strip()
            caption = parts[2].strip()
            abs_path: Path | None = None
            if len(parts) >= 4 and parts[3].strip():
                p = Path(parts[3].strip().strip('"'))
                if p.is_file():
                    abs_path = p.resolve()
            if video_name and caption:
                self._rows.append((video_name, caption, abs_path))

    def find_best(self, query: str, min_score: float = 0.08) -> RetrievalResult | None:
        if not self._rows:
            self.load()
        if not self._rows:
            return None
        best: tuple[float, str, str, Path | None] | None = None
        for video_name, caption, abs_path in self._rows:
            s = _score(query, caption)
            if best is None or s > best[0]:
                best = (s, video_name, caption, abs_path)
        if best is None:
            return None
        score, video_name, caption, abs_path = best
        if score < min_score:
            return None
        if abs_path is not None and abs_path.is_file():
            vp = abs_path
        else:
            vp = _resolve_video(self.videos_root, video_name)
        if not vp.is_file():
            return None
        return RetrievalResult(
            video_path=vp.resolve(),
            caption=caption,
            score=score,
            video_name=video_name,
        )

    def sample_paths(self, limit: int = 24) -> list[str]:
        if not self._rows:
            self.load()
        out: list[str] = []
        for video_name, _, abs_path in self._rows[:limit]:
            if abs_path is not None and abs_path.is_file():
                vp = abs_path
            else:
                vp = _resolve_video(self.videos_root, video_name)
            if vp.is_file():
                out.append(str(vp))
        return out
