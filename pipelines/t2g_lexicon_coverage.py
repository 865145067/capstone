from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def _read_sentences(path: Path) -> list[str]:
    out: list[str] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        x = ln.strip()
        if not x or x.startswith("#"):
            continue
        out.append(x)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=Path, default=ROOT / "configs" / "repro_sentences.txt")
    ap.add_argument("--lexicon", type=Path, default=ROOT / "configs" / "t2g_lexicon.sample.json")
    ap.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "artifacts" / "reports" / "t2g_lexicon_coverage.json",
    )
    args = ap.parse_args()

    if not args.sentences.is_file():
        raise FileNotFoundError(f"Sentence file not found: {args.sentences}")
    if not args.lexicon.is_file():
        raise FileNotFoundError(f"Lexicon file not found: {args.lexicon}")

    lex = json.loads(args.lexicon.read_text(encoding="utf-8"))
    if not isinstance(lex, dict):
        raise ValueError("Lexicon JSON must be an object: {token: relative_mp4_path}")
    lex_tokens = {str(k).lower() for k in lex.keys()}

    rows: list[dict] = []
    sentences = _read_sentences(args.sentences)
    covered = 0
    all_missing: dict[str, int] = {}

    for s in sentences:
        toks = _tokens(s)
        uniq = list(dict.fromkeys(toks))
        miss = [t for t in uniq if t not in lex_tokens]
        ok = len(miss) == 0
        if ok:
            covered += 1
        for t in miss:
            all_missing[t] = all_missing.get(t, 0) + 1
        rows.append(
            {
                "sentence": s,
                "tokens": uniq,
                "covered": ok,
                "missing_tokens": miss,
            }
        )

    report = {
        "total_sentences": len(rows),
        "fully_covered_sentences": covered,
        "coverage_rate": 0.0 if not rows else round(covered / len(rows), 4),
        "missing_token_counts": dict(sorted(all_missing.items(), key=lambda x: (-x[1], x[0]))),
        "rows": rows,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote: {args.output_json}")
    print(
        f"[summary] total={report['total_sentences']} covered={report['fully_covered_sentences']} "
        f"coverage_rate={report['coverage_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

