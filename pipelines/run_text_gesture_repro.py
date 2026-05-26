from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.generation_service import GenerationService


def _read_sentences(path: Path) -> list[str]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        x = ln.strip()
        if not x or x.startswith("#"):
            continue
        rows.append(x)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sentences",
        type=Path,
        default=ROOT / "configs" / "repro_sentences.txt",
        help="Text file with one sentence per line.",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "artifacts" / "reports" / "t2g_repro_report.json",
        help="Where to write reproducibility report.",
    )
    args = ap.parse_args()

    if not args.sentences.is_file():
        raise FileNotFoundError(f"Sentence file not found: {args.sentences}")

    service = GenerationService()
    sentences = _read_sentences(args.sentences)
    rows: list[dict] = []

    ok_count = 0
    for s in sentences:
        try:
            out = service.text_to_gesture_animation(s)
            rows.append({"sentence": s, "ok": True, "output": out, "error": ""})
            ok_count += 1
        except Exception as e:
            rows.append({"sentence": s, "ok": False, "output": "", "error": str(e)})

    report = {
        "total": len(rows),
        "ok": ok_count,
        "failed": len(rows) - ok_count,
        "success_rate": 0.0 if not rows else round(ok_count / len(rows), 4),
        "rows": rows,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote: {args.output_json}")
    print(
        f"[summary] total={report['total']} ok={report['ok']} failed={report['failed']} "
        f"success_rate={report['success_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

