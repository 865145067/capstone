"""
Download a thesis-sized subset of capstone datasets to D:\\capstone_data (or --root).

What gets downloaded (automated):
  - LibriSpeech: train-clean-100, dev-clean, test-clean (OpenSLR, ~7 GB)
  - WLASL: Hugging Face dataset snapshot Voxel51/WLASL (~5 GB class; actual hub size varies)
  - WLASL: shallow clone of dxli94/WLASL for JSON / license / scripts (no videos from YouTube)
  - MS-ASL: shallow clone of microsoft/MSASL for metadata and class lists (videos are external URLs)

Not auto-downloaded (too large or manual license steps; folders + notes are created):
  - How2Sign full RGB, RWTH-PHOENIX full — see DATA_LAYOUT.txt on the data root

Usage:
  python pipelines/download_capstone_data.py
  python pipelines/download_capstone_data.py --root D:/capstone_data --skip-hf-wlasl
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None  # type: ignore

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_ROOT = Path("D:/capstone_data")

# OpenSLR LibriSpeech (https://www.openslr.org/12)
LIBRI_FILES: list[tuple[str, str]] = [
    ("https://www.openslr.org/resources/12/train-clean-100.tar.gz", "train-clean-100.tar.gz"),
    ("https://www.openslr.org/resources/12/dev-clean.tar.gz", "dev-clean.tar.gz"),
    ("https://www.openslr.org/resources/12/test-clean.tar.gz", "test-clean.tar.gz"),
]


def _download(url: str, dest: Path, chunk: int = 1024 * 1024) -> None:
    if requests is None:
        raise RuntimeError("Install requests: pip install requests")

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    resume = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "capstone-download/1.0"}
    if resume:
        headers["Range"] = f"bytes={resume}-"

    r = requests.get(url, headers=headers, stream=True, timeout=120)
    if r.status_code == 416:
        part.unlink(missing_ok=True)
        resume = 0
        r = requests.get(url, headers={"User-Agent": "capstone-download/1.0"}, stream=True, timeout=120)
    if resume and r.status_code == 200:
        part.unlink(missing_ok=True)
        resume = 0
        r = requests.get(url, headers={"User-Agent": "capstone-download/1.0"}, stream=True, timeout=120)

    r.raise_for_status()

    total = r.headers.get("Content-Length")
    total_b = int(total) + resume if total and resume else (int(total) if total else None)

    mode = "ab" if resume and r.status_code == 206 else "wb"
    if mode == "wb":
        part.unlink(missing_ok=True)

    got = resume
    with open(part, mode) as f:
        for block in r.iter_content(chunk_size=chunk):
            if not block:
                continue
            f.write(block)
            got += len(block)
            if total_b:
                print(f"\r  {dest.name}  {got / (1024**2):.1f} MB", end="", flush=True)
    print()
    part.replace(dest)


def _extract_targz(archive: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        # Python 3.12+ supports filter= for safer extraction
        kwargs = {"filter": "data"} if sys.version_info >= (3, 12) else {}
        tf.extractall(path=dest_dir, **kwargs)


def _write_layout(root: Path, extra: list[str]) -> None:
    lines = [
        f"capstone_data_root: {root.resolve()}",
        "",
        "directories:",
        "  librispeech/     LibriSpeech train-clean-100 + dev-clean + test-clean",
        "  wlasl/huggingface/   HF dataset Voxel51/WLASL (if downloaded)",
        "  wlasl/wlasl_repo/    Official WLASL repo clone (JSON, license; not all raw videos)",
        "  msasl/MS-ASL/        Microsoft MS-ASL metadata package (manual download) or repo clone fallback",
        "  common_voice/        optional placeholder for future English subset",
        "  how2sign/            placeholder (full RGB is huge; use keypoints subset manually if needed)",
        "  phoenix/             placeholder (RWTH-PHOENIX ~39 GB; download manually if needed)",
        "",
        "notes:",
        "  - Speech stack uses Whisper pretrained; LibriSpeech is for evaluation/finetune experiments.",
        "  - Gesture training should point gesture_config.data_root at wlasl/ (see runtime_config).",
        "  - MS-ASL is often distributed as MS-ASL.zip metadata package (not stable as a public GitHub repo).",
        "",
        "download log:",
        *extra,
    ]
    (root / "DATA_LAYOUT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _git_shallow_clone(url: str, dest: Path) -> None:
    if dest.is_dir() and (dest / ".git").is_dir():
        print(f"  skip clone (exists): {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main() -> int:
    global requests

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Data root (default D:/capstone_data)")
    parser.add_argument("--skip-librispeech", action="store_true")
    parser.add_argument("--skip-hf-wlasl", action="store_true")
    parser.add_argument("--skip-git", action="store_true")
    args = parser.parse_args()

    if requests is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "requests", "-q"], check=True)
        import importlib

        requests = importlib.import_module("requests")

    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    libri_dir = root / "librispeech"
    wlasl_dir = root / "wlasl"
    msasl_dir = root / "msasl"
    for d in (libri_dir, wlasl_dir, msasl_dir, root / "common_voice", root / "how2sign", root / "phoenix"):
        d.mkdir(parents=True, exist_ok=True)

    # LibriSpeech
    if not args.skip_librispeech:
        arch_dir = libri_dir / "_archives"
        arch_dir.mkdir(parents=True, exist_ok=True)
        extract_root = libri_dir / "LibriSpeech"
        expected_dirs = {
            "train-clean-100.tar.gz": extract_root / "train-clean-100",
            "dev-clean.tar.gz": extract_root / "dev-clean",
            "test-clean.tar.gz": extract_root / "test-clean",
        }
        for url, name in LIBRI_FILES:
            dest = arch_dir / name
            exp = expected_dirs.get(name)
            if exp and exp.is_dir():
                print(f"skip (already extracted): {name}")
                continue
            print(f"downloading {name} ...")
            try:
                _download(url, dest)
                log.append(f"ok: {url} -> {dest}")
            except Exception as e:
                log.append(f"fail libri {name}: {e}")
                print(f"ERROR: {e}", file=sys.stderr)
                return 1
            print(f"extracting {name} -> {libri_dir}")
            try:
                _extract_targz(dest, libri_dir)
                log.append(f"extracted: {name}")
            except Exception as e:
                log.append(f"fail extract {name}: {e}")
                print(f"ERROR extract: {e}", file=sys.stderr)
                return 1

    # Hugging Face WLASL snapshot (video samples; C-UDA)
    if not args.skip_hf_wlasl:
        try:
            from huggingface_hub import get_token
            from huggingface_hub import snapshot_download
        except ImportError:
            print("Installing huggingface_hub ...")
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"], check=True)
            from huggingface_hub import get_token
            from huggingface_hub import snapshot_download

        hf_dest = wlasl_dir / "huggingface"
        print("downloading Hugging Face dataset Voxel51/WLASL (this may take a while)...")
        # Resolve token: env first (most reliable), then CLI cache from `hf auth login`.
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
        snap_kw: dict = dict(
            repo_id="Voxel51/WLASL",
            repo_type="dataset",
            local_dir=str(hf_dest),
        )
        if hf_token:
            snap_kw["token"] = hf_token
            print("Hugging Face: using token (env or cached login).", file=sys.stderr)
        else:
            # Public dataset: anonymous download works; token=True would require a logged-in user.
            print(
                "WARNING: No HF token found. Using anonymous access; set HF_TOKEN if you hit HTTP 429.\n"
                "  python -m huggingface_hub.cli.hf auth login\n"
                "or set:  $env:HF_TOKEN = 'hf_...'",
                file=sys.stderr,
            )
        # Single-file downloads reduce resolver rate limits (429) on this dataset.
        try:
            snap_kw["max_workers"] = int(os.environ.get("HF_MAX_WORKERS", "1"))
        except ValueError:
            snap_kw["max_workers"] = 1
        try:
            try:
                snapshot_download(**snap_kw)
            except TypeError:
                snap_kw.pop("max_workers", None)
                snapshot_download(**snap_kw)
            log.append("ok: huggingface Voxel51/WLASL snapshot")
        except Exception as e:
            log.append(f"fail hf WLASL: {e}")
            print(f"HF WLASL failed (you can retry or use official YouTube kit): {e}", file=sys.stderr)

    # Shallow clones for metadata / reproducibility
    if not args.skip_git:
        try:
            _git_shallow_clone("https://github.com/dxli94/WLASL.git", wlasl_dir / "wlasl_repo")
            log.append("ok: git dxli94/WLASL")
        except Exception as e:
            log.append(f"fail git WLASL: {e}")
            print(f"git clone WLASL failed: {e}", file=sys.stderr)
        # Support manual metadata package location first (what we use now):
        manual_msasl = msasl_dir / "MS-ASL"
        if manual_msasl.is_dir():
            log.append(f"ok: msasl metadata exists at {manual_msasl}")
            print(f"  skip clone (found manual MS-ASL): {manual_msasl}")
        else:
            try:
                _git_shallow_clone("https://github.com/microsoft/MSASL.git", msasl_dir / "MSASL")
                log.append("ok: git microsoft/MSASL")
            except Exception as e:
                log.append(f"fail git MSASL: {e}")
                print(
                    "git clone MSASL failed. Use Microsoft Download Center 'MS-ASL.zip' "
                    f"and extract to {manual_msasl}. Error: {e}",
                    file=sys.stderr,
                )

    _write_layout(root, log)
    print(f"Done. Layout written to {root / 'DATA_LAYOUT.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
