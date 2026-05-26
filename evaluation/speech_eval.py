from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import soundfile as sf

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from services.speech_service import SpeechService


def _normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _edit_distance(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def _wer(ref: str, hyp: str) -> float:
    r = _normalize_text(ref).split()
    h = _normalize_text(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    return _edit_distance(r, h) / len(r)


def _collect_librispeech_pairs(root: Path, split: str, max_samples: int) -> list[tuple[Path, str]]:
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"LibriSpeech split not found: {split_dir}")
    pairs: list[tuple[Path, str]] = []
    for txt in split_dir.rglob("*.txt"):
        with open(txt, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                utt_id, trans = line.split(" ", 1)
                flac = txt.parent / f"{utt_id}.flac"
                if flac.is_file():
                    pairs.append((flac, trans))
                    if len(pairs) >= max_samples:
                        return pairs
    return pairs


def evaluate_speech(librispeech_root: Path, split: str = "test-clean", max_samples: int = 50) -> dict:
    pairs = _collect_librispeech_pairs(librispeech_root, split=split, max_samples=max_samples)
    service = SpeechService()
    wers: list[float] = []
    for audio_path, ref in pairs:
        audio_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if hasattr(audio_np, "ndim") and audio_np.ndim == 2:
            audio_np = audio_np.mean(axis=1)
        hyp = service.transcribe_audio(audio_np, int(sr))
        wers.append(_wer(ref, hyp))
    mean_wer = sum(wers) / len(wers) if wers else 1.0
    return {
        "split": split,
        "samples": len(wers),
        "wer": mean_wer,
        "librispeech_root": str(librispeech_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--librispeech-root", type=str, default="D:/capstone_data/librispeech/LibriSpeech")
    parser.add_argument("--split", type=str, default="test-clean")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--save-json", type=str, default="")
    args = parser.parse_args()

    out = evaluate_speech(Path(args.librispeech_root), split=args.split, max_samples=args.max_samples)
    print(out)
    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=True, indent=2)
        print(f"saved speech eval json: {p}")


if __name__ == "__main__":
    main()
