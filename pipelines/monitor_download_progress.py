"""
Watch capstone data download progress without touching the downloader process.

- Only reads file sizes under the data root (read-only).
- Uses HTTP HEAD on OpenSLR URLs to show % for *.tar.gz.part files.
- Shows Hugging Face folder size growth under wlasl/huggingface/ (total unknown).
- Optional: exit when DATA_LAYOUT.txt is written/updated by download_capstone_data.py.

Run in a second terminal while download runs:

  python pipelines/monitor_download_progress.py --root D:/capstone_data

Wait until the download script finishes (detects DATA_LAYOUT.txt update):

  python pipelines/monitor_download_progress.py --root D:/capstone_data --wait

No extra deps beyond ``requests`` (same as download script).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None  # type: ignore

# Same URLs as download_capstone_data.py (OpenSLR LibriSpeech)
LIBRI_NAMES = [
    "train-clean-100.tar.gz",
    "dev-clean.tar.gz",
    "test-clean.tar.gz",
]
LIBRI_URLS = {
    "train-clean-100.tar.gz": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "dev-clean.tar.gz": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean.tar.gz": "https://www.openslr.org/resources/12/test-clean.tar.gz",
}


def _human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0:
            return f"{n:.2f} {u}"
        n /= 1024.0
    return f"{n:.2f} PB"


def _bar(pct: float, width: int = 28) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _head_length(url: str) -> int | None:
    if requests is None:
        return None
    try:
        r = requests.head(url, allow_redirects=True, timeout=15)
        r.raise_for_status()
        cl = r.headers.get("Content-Length")
        if cl:
            return int(cl)
    except Exception:
        return None
    return None


def _dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor D: capstone data download (read-only).")
    parser.add_argument("--root", type=Path, default=Path("D:/capstone_data"))
    parser.add_argument("--interval", type=float, default=1.0, help="Refresh seconds (default 1.0)")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Exit 0 when DATA_LAYOUT.txt is created or updated after monitor start (download finished).",
    )
    parser.add_argument(
        "--max-wait-hours",
        type=float,
        default=0.0,
        help="With --wait, give up after N hours (0 = no limit).",
    )
    args = parser.parse_args()

    if requests is None:
        import importlib
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "requests", "-q"], check=True)
        globals()["requests"] = importlib.import_module("requests")

    root: Path = args.root
    arch = root / "librispeech" / "_archives"
    layout = root / "DATA_LAYOUT.txt"
    hf_dir = root / "wlasl" / "huggingface"

    if layout.exists():
        start_mtime = layout.stat().st_mtime
    else:
        start_mtime = 0.0

    totals: dict[str, int | None] = {}
    for name in LIBRI_NAMES:
        url = LIBRI_URLS[name]
        totals[name] = _head_length(url)

    deadline = None
    if args.wait and args.max_wait_hours > 0:
        deadline = time.monotonic() + args.max_wait_hours * 3600.0

    last_hf: int | None = None
    hf_cached_sz = 0
    hf_cached_at = 0.0
    hf_refresh_sec = 8.0
    t0 = time.monotonic()

    print("Monitoring (read-only). Ctrl+C to stop. No effect on the downloader.\n")

    try:
        while True:
            elapsed = time.monotonic() - t0
            lines: list[str] = []
            lines.append(f"root: {root.resolve()}  |  elapsed {elapsed / 60.0:.1f} min")
            lines.append("")

            # LibriSpeech .part files
            active_http = False
            for name in LIBRI_NAMES:
                part = arch / f"{name}.part"
                dest = arch / name
                total = totals.get(name)
                if part.is_file():
                    active_http = True
                    got = part.stat().st_size
                    if total and total > 0:
                        pct = 100.0 * got / total
                        lines.append(
                            f"LibriSpeech  {name:26}  {_human(got)} / {_human(total)}  {_bar(pct)}  {pct:5.1f}%"
                        )
                    else:
                        lines.append(f"LibriSpeech  {name:26}  {_human(got)}  (total size unknown — HEAD failed)")
                elif dest.is_file():
                    sz = dest.stat().st_size
                    if total and total > 0:
                        ok = "OK" if sz >= total * 0.99 else "?"
                        lines.append(f"LibriSpeech  {name:26}  archive {_human(sz)}  [{ok}]")
                    else:
                        lines.append(f"LibriSpeech  {name:26}  archive {_human(sz)}")
                else:
                    lines.append(f"LibriSpeech  {name:26}  (not started yet or cleaned)")

            lines.append("")
            if not active_http:
                lines.append("HTTP download: idle (between files, extracting, or in git/huggingface step).")

            # HF folder size (rough indicator while snapshot_download runs)
            now = time.monotonic()
            if hf_dir.is_dir() and (now - hf_cached_at >= hf_refresh_sec or hf_cached_at == 0.0):
                new_sz = _dir_size(hf_dir)
                d = 0 if last_hf is None else max(0, new_sz - last_hf)
                last_hf = new_sz
                hf_cached_sz = new_sz
                hf_cached_at = now
                hf_note = f"total {_human(hf_cached_sz)}  (+{_human(d)} since last refresh)"
            elif hf_dir.is_dir():
                hf_note = f"total {_human(hf_cached_sz)}  (next dir scan in {max(0.0, hf_refresh_sec - (now - hf_cached_at)):.0f}s)"
                d = 0
            else:
                hf_note = ""

            if hf_dir.is_dir():
                lines.append(f"HF WLASL    {hf_dir.name}/  {hf_note}")
            else:
                lines.append("HF WLASL    (folder not created yet)")

            # Git clones
            for label, sub in (
                ("WLASL git", root / "wlasl" / "wlasl_repo"),
                ("MS-ASL git", root / "msasl" / "MSASL"),
            ):
                if sub.is_dir() and (sub / ".git").is_dir():
                    lines.append(f"{label:12} {sub}  (present)")
                elif sub.is_dir():
                    lines.append(f"{label:12} {sub}  (no .git yet — clone may be in progress)")
                else:
                    lines.append(f"{label:12} (not present yet)")

            lines.append("")
            if layout.is_file():
                lines.append(f"DATA_LAYOUT.txt  mtime={time.ctime(layout.stat().st_mtime)}")
            else:
                lines.append("DATA_LAYOUT.txt  (not written yet — download script still running or not started)")

            if os.name == "nt":
                os.system("cls")
            else:
                sys.stdout.write("\x1b[2J\x1b[H")

            print("\n".join(lines))

            if args.wait and layout.is_file() and layout.stat().st_mtime > start_mtime + 0.5:
                print("\nDone: DATA_LAYOUT.txt was updated — download script likely finished. Exiting.")
                return 0

            if deadline is not None and time.monotonic() > deadline:
                print("\nMax wait exceeded.")
                return 2

            time.sleep(max(0.2, args.interval))
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
