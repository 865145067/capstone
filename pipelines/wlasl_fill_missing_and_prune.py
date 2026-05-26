"""
Try to download as many missing WLASL clips as possible, then prune metadata to disk.

Step 1 (optional): ``--hf-resync`` — refresh Hugging Face ``Voxel51/WLASL`` snapshot.
Step 2: ``download_wlasl_missing.py`` with sensible defaults:
  - ``WLASL_HTTP_INSECURE=1`` for legacy TLS hosts
  - ``--youtube-first`` — try YouTube before dead static sites
  - ``--skip-url-substring handspeak.com`` — skip known-broken WLASL handspeak URLs

Step 3: ``prune_wlasl_json_to_disk.py --replace-original`` — drop any instance still
without a local ``.mp4``; keep full URLs in ``WLASL_v0.3.source.json`` for future download runs.

Large runs can take many hours. Use ``--download-args ...`` to pass extra flags (e.g.
``--limit 100`` for testing).

Example:
  python pipelines/wlasl_fill_missing_and_prune.py --root D:/capstone_data/wlasl
  python pipelines/wlasl_fill_missing_and_prune.py --root D:/capstone_data/wlasl --skip-download
  python pipelines/wlasl_fill_missing_and_prune.py --root D:/capstone_data/wlasl --download-args "--limit 20"
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("D:/capstone_data/wlasl"))
    ap.add_argument("--hf-resync", action="store_true")
    ap.add_argument("--skip-download", action="store_true", help="Only run prune step")
    ap.add_argument(
        "--download-args",
        default="",
        help="Extra arguments for download_wlasl_missing.py (quoted), e.g. --limit 50 --cookies-from-browser edge",
    )
    ap.add_argument(
        "--no-handspeak-skip",
        action="store_true",
        help="Do not pass --skip-url-substring handspeak.com",
    )
    ap.add_argument("--no-youtube-first", action="store_true")
    args = ap.parse_args()

    env = os.environ.copy()
    env["WLASL_HTTP_INSECURE"] = "1"

    dl = _PROJECT_ROOT / "pipelines" / "download_wlasl_missing.py"
    pr = _PROJECT_ROOT / "pipelines" / "prune_wlasl_json_to_disk.py"

    if not args.skip_download:
        cmd = [sys.executable, str(dl), "--root", str(args.root)]
        if not args.no_youtube_first:
            cmd.append("--youtube-first")
        if not args.no_handspeak_skip:
            cmd.extend(["--skip-url-substring", "handspeak.com"])
        if args.hf_resync:
            cmd.append("--hf-resync")
        if args.download_args.strip():
            cmd.extend(shlex.split(args.download_args))
        print("[wlasl_fill] ", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(_PROJECT_ROOT), env=env)
        if r.returncode != 0:
            print(f"[wlasl_fill] download exited with {r.returncode} (continuing to prune)", file=sys.stderr)

    cmd2 = [sys.executable, str(pr), "--root", str(args.root), "--replace-original"]
    print("[wlasl_fill] ", " ".join(cmd2), flush=True)
    r2 = subprocess.run(cmd2, cwd=str(_PROJECT_ROOT))
    return int(r2.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
