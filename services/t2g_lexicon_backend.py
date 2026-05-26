from __future__ import annotations

import re
import subprocess
from pathlib import Path


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def synthesize_from_lexicon(
    text: str,
    lexicon_json: Path,
    clips_root: Path,
    out_path: Path,
) -> tuple[str, dict]:
    import json

    if not lexicon_json.is_file():
        raise FileNotFoundError(f"Lexicon file not found: {lexicon_json}")
    if not clips_root.is_dir():
        raise FileNotFoundError(f"Clip directory not found: {clips_root}")

    lex = json.loads(lexicon_json.read_text(encoding="utf-8"))
    if not isinstance(lex, dict):
        raise ValueError("Lexicon JSON must be an object: {token: relative_mp4_path}")

    tokens = _tokenize(text)
    matched: list[Path] = []
    missing: list[str] = []
    for tok in tokens:
        rel = lex.get(tok)
        if not rel:
            missing.append(tok)
            continue
        p = clips_root / str(rel)
        if p.is_file():
            matched.append(p)
        else:
            missing.append(tok)

    if not matched:
        raise RuntimeError("No sign clips matched input tokens; cannot synthesize video.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = out_path.with_suffix(".concat.txt")
    lines = [f"file '{str(p).replace('\\\\', '/')}'" for p in matched]
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        str(out_path),
    ]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"ffmpeg concat failed: {r.stdout[-1200:]}")

    meta = {
        "tokens": tokens,
        "matched_count": len(matched),
        "missing_tokens": missing,
        "concat_file": str(concat_file),
    }
    return str(out_path), meta

