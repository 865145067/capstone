"""
Plan 1+4: LLM splits English into short phrases → each phrase retrieves a DailyMoth clip → ffmpeg concat.

Requires OPENAI_API_KEY (or compatible chat API) for splitting. Falls back to single-phrase retrieval if LLM fails.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from services.t2g_retrieval_service import T2GRetrievalIndex, t2g_query_word_count


def _split_phrases_rule_based(text: str, max_phrases: int = 8) -> list[str]:
    """No-LLM fallback: split on sentence boundaries."""
    t = (text or "").strip()
    if not t:
        return []
    parts = re.split(r"(?<=[.!?])\s+", t)
    out = [p.strip() for p in parts if p.strip()]
    if len(out) > 1:
        return out[:max_phrases]
    # comma / semicolon
    parts = re.split(r"[,;]\s+", t)
    out = [p.strip() for p in parts if p.strip()]
    return out[:max_phrases] if out else [t]


def split_phrases_llm(text: str, model: str | None = None) -> tuple[list[str], str]:
    """Use chat model to split user text into short retrievable English phrases (JSON array).

    Returns (phrases, note). On missing key / timeout / error, falls back to rule-based split.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _split_phrases_rule_based(text), "LLM split skipped: OPENAI_API_KEY not set (using rule-based split)."

    try:
        from openai import OpenAI
    except ImportError:
        return _split_phrases_rule_based(text), "LLM split skipped: openai package missing (using rule-based split)."

    base = os.environ.get("OPENAI_BASE_URL", "").strip() or os.environ.get("OPENAI_API_BASE", "").strip()
    kwargs: dict = {"api_key": api_key}
    if base:
        kwargs["base_url"] = base.rstrip("/")
    try:
        to = float(os.environ.get("OPENAI_TIMEOUT", "180").strip() or "180")
    except ValueError:
        to = 180.0
    kwargs["timeout"] = to
    client = OpenAI(**kwargs)
    m = (model or os.environ.get("OPENAI_LLM_MODEL", "gpt-4o-mini")).strip() or "gpt-4o-mini"

    prompt = (
        "Split the following English into 2-6 short phrases (each should be easy to match to TV news captions). "
        "Return ONLY a JSON array of strings, no markdown.\n\nText:\n"
    )
    try:
        r = client.chat.completions.create(
            model=m,
            messages=[
                {"role": "system", "content": "You output only valid JSON arrays of English strings."},
                {"role": "user", "content": prompt + text},
            ],
            temperature=0.2,
        )
    except Exception as e:
        return _split_phrases_rule_based(text), f"LLM split failed ({type(e).__name__}: {e}) — using rule-based split."

    raw = (r.choices[0].message.content or "").strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        arr = json.loads(raw)
    except json.JSONDecodeError:
        return _split_phrases_rule_based(text), "LLM returned non-JSON — using rule-based split."
    if not isinstance(arr, list):
        return _split_phrases_rule_based(text), "LLM JSON was not an array — using rule-based split."
    out = [str(x).strip() for x in arr if str(x).strip()]
    if out:
        return out[:10], "LLM phrase split OK."
    return _split_phrases_rule_based(text), "LLM returned no usable phrases — using rule-based split."


def multiretrieve_concat(
    text: str,
    manifest: Path,
    videos_root: Path,
    out_mp4: Path,
    min_score: float = 0.28,
    use_llm_split: bool = True,
    *,
    word_manifest: Path | None = None,
    word_videos_root: Path | None = None,
    word_max_query_words: int = 2,
    word_min_score: float = 0.15,
) -> tuple[str, str]:
    """
    Returns (output_path, detail_text).

    If ``word_manifest`` exists and the query has at most ``word_max_query_words`` tokens,
    retrieval uses that manifest first (e.g. WLASL gloss rows) so inputs like "how" / "you"
    map to single-sign clips instead of long DailyMoth captions.
    """
    text_clean = (text or "").strip()
    if (
        word_manifest is not None
        and word_manifest.is_file()
        and t2g_query_word_count(text_clean) <= int(word_max_query_words)
    ):
        wroot = word_videos_root if word_videos_root is not None else videos_root
        widx = T2GRetrievalIndex(word_manifest, wroot)
        res = widx.find_best(text_clean, min_score=float(word_min_score))
        if res is not None:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copyfile(res.video_path, out_mp4)
            detail = (
                f"Word-manifest match (≤{word_max_query_words} words): score={res.score:.3f}, "
                f"caption={res.caption!r}, file={res.video_path.name}"
            )
            return str(out_mp4.resolve()), detail

    idx = T2GRetrievalIndex(manifest, videos_root)
    idx.load()

    split_note = ""
    if use_llm_split:
        phrases, split_note = split_phrases_llm(text)
    else:
        phrases = _split_phrases_rule_based(text)
        split_note = "Rule-based split (t2g_llm_split=false)."
    if not phrases:
        phrases = [text.strip()]

    clips: list[Path] = []
    lines: list[str] = []
    for ph in phrases:
        res = idx.find_best(ph, min_score=min_score)
        if res is None:
            lines.append(f"[skip] no clip for: {ph[:80]}")
            continue
        clips.append(res.video_path)
        lines.append(f"• {ph[:100]} → {res.video_path.name} (score={res.score:.3f})")

    if not clips:
        raise RuntimeError(
            "No clips matched any phrase. Try news-style English closer to the dataset, "
            "or lower t2g_retrieval_min_score in generation_config.yaml."
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if len(clips) == 1:
        import shutil

        shutil.copyfile(clips[0], out_mp4)
    else:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            lst = Path(f.name)
            for p in clips:
                ap = p.resolve().as_posix().replace("'", "'\\''")
                f.write(f"file '{ap}'\n")
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out_mp4)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if r.returncode != 0 or not out_mp4.is_file():
                raise RuntimeError(r.stdout[-1200:] if r.stdout else "ffmpeg failed")
        finally:
            lst.unlink(missing_ok=True)

    detail = split_note + "\n\nPhrases:\n" + "\n".join(phrases[:12]) + "\n\nMatches:\n" + "\n".join(lines)
    return str(out_mp4.resolve()), detail
