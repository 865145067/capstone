from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


BASE_URL = "https://dl.fbaipublicfiles.com/dailymoth-70h"
ALL_FILES = [
    "raw_videos.tar.gz",
    "blurred_clips.tar.gz",
    "unblurred_clips.tar.gz",
    "manifests.tar.gz",
]


def _run(cmd: list[str]) -> None:
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="D:/capstone_data/dailymoth")
    ap.add_argument("--full", action="store_true", help="Download all archives; default is manifests only.")
    args = ap.parse_args()

    files = ALL_FILES if args.full else ["manifests.tar.gz"]
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Download inside WSL so paths and tar behavior are consistent.
    for name in files:
        cmd = [
            "wsl",
            "-d",
            "Ubuntu",
            "-e",
            "bash",
            "-lc",
            (
                f"cd /mnt/{dest.drive[0].lower()}/{dest.as_posix().split(':',1)[1].lstrip('/')} "
                f"&& wget --continue {BASE_URL}/{name}"
            ),
        ]
        _run(cmd)

    # Extract downloaded archives.
    joined = " ".join(files)
    extract_cmd = [
        "wsl",
        "-d",
        "Ubuntu",
        "-e",
        "bash",
        "-lc",
        (
            f"cd /mnt/{dest.drive[0].lower()}/{dest.as_posix().split(':',1)[1].lstrip('/')} "
            f"&& for f in {joined}; do tar -xvmf \"$f\"; done"
        ),
    ]
    _run(extract_cmd)

    print(f"[ok] downloaded+extracted: {files}")
    print(f"[ok] destination: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

