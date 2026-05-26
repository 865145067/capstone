"""
Download WLASL clips that exist in WLASL_v0.3.json but are not in the Hugging Face snapshot.

The HF dataset (Voxel51/WLASL) hosts ~11,880 mp4 files; the JSON lists more video_ids.
This script fills the gap into:

  <data_root>/extra_videos/<video_id>.mp4

aligned with datasets/wlasl_dataset.py (huggingface/data first, then extra_videos).

Sources:
  - YouTube / youtu.be: yt-dlp (install: pip install yt-dlp)
  - Direct http(s) .mp4 or generic URLs: requests stream download
  - aslpro.com (Flash .swf): skipped (not mp4; needs separate conversion)

Usage:
  python pipelines/download_wlasl_missing.py --root D:/capstone_data/wlasl
  python pipelines/download_wlasl_missing.py --root D:/capstone_data/wlasl --hf-resync
  python pipelines/download_wlasl_missing.py --root D:/capstone_data/wlasl --dry-run
  python pipelines/download_wlasl_missing.py --root D:/capstone_data/wlasl --limit 50

Metadata file: if ``WLASL_v0.3.source.json`` exists (full instance list), it is used instead of
``WLASL_v0.3.json`` so training can keep a **pruned** JSON while downloads still see all URLs.
Create ``source`` via ``prune_wlasl_json_to_disk.py --replace-original``.

YouTube (2025+): rate limits and optional **PO Token** — see wiki *Extractors → YouTube* and *PO Token Guide*:
  https://github.com/yt-dlp/yt-dlp/wiki/Extractors#youtube
  https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide

  - ``pip install -U yt-dlp`` (keep current).
  - Default sleep between URLs is **5–10 s** (guest limit ~300 videos/hour). Override with ``--sleep-min`` / ``--sleep-max``
    or env ``YTDLP_SLEEP_MIN`` / ``YTDLP_SLEEP_MAX``.
  - Cookies: prefer **exported Netscape** file via ``YTDLP_COOKIES`` (incognito YouTube login → export → see wiki
    *Exporting YouTube cookies*). Avoid ``--cookies-from-browser`` if you hit DPAPI / DB lock errors on Windows.
  - **PO Token (recommended, 2025 wiki):** manual one-off tokens are discouraged; use a **PO Token Provider plugin**
    (tokens are often per-video). Typical setup:
    1) ``pip install -U yt-dlp`` (need a recent release, see plugin README).
    2) ``pip install -U bgutil-ytdlp-pot-provider`` (featured plugin; see PO Token Guide).
    3) Run the provider **HTTP server** (easiest: ``docker run --name bgutil-provider -d --init -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider``),
       default URL ``http://127.0.0.1:4416`` — then ``yt-dlp`` / this script usually needs **no** extra flags.
       If you change the port, pass e.g. ``YTDLP_EXTRA_ARGS=--extractor-args "youtubepot-bgutilhttp:base_url=http://127.0.0.1:8080"``.
    Alternatives: **yt-dlp-getpot-wpc** (browser-based), other plugins under GitHub topic ``yt-dlp-pot-provider``.
    Legacy: ``YOUTUBE_PO_TOKEN`` / ``YTDLP_EXTRACTOR_ARGS`` may still work in some cases; prefer plugins when downloads fail with 403 / no formats.
  - Optional: ``YTDLP_USER_AGENT`` = full browser User-Agent string (match the browser used for cookies).
  - If ``No video formats found``: the script retries with ``-f best`` and then ``player_client=android``
    (set ``YTDLP_NO_FORMAT_FALLBACK=1`` to disable). Still failing often means **PO Token** (see wiki) or
    the video is blocked / not available to any client.

Some legacy direct URLs (e.g. old SignBank hosts) fail TLS verification. Only if you accept the risk:
  set WLASL_HTTP_INSECURE=1
  (requests will use verify=False for http(s) direct downloads — not applied to yt-dlp)
"""

from __future__ import annotations

import argparse
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _hf_resync(hf_dest: Path) -> None:
    try:
        from huggingface_hub import get_token, snapshot_download
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"], check=True)
        from huggingface_hub import get_token, snapshot_download

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    snap_kw: dict = dict(
        repo_id="Voxel51/WLASL",
        repo_type="dataset",
        local_dir=str(hf_dest),
        # Public dataset: omit token unless set (token=True requires a logged-in user).
        token=hf_token if hf_token else None,
    )
    try:
        snap_kw["max_workers"] = int(os.environ.get("HF_MAX_WORKERS", "1"))
    except ValueError:
        snap_kw["max_workers"] = 1
    print("HF: snapshot_download Voxel51/WLASL ->", hf_dest, flush=True)
    try:
        snapshot_download(**snap_kw)
    except TypeError:
        snap_kw.pop("max_workers", None)
        snapshot_download(**snap_kw)


def _resolve_download_json_path(root: Path, explicit: Path | None) -> Path:
    """Prefer ``WLASL_v0.3.source.json`` (full list) so downloads keep working after training JSON is pruned."""
    if explicit is not None and explicit.is_file():
        return explicit
    sk = root / "wlasl_repo" / "start_kit"
    src = sk / "WLASL_v0.3.source.json"
    default = sk / "WLASL_v0.3.json"
    if src.is_file():
        return src
    return default


def _collect_missing(json_path: Path, hf_data: Path, extra: Path) -> dict[str, str]:
    import json

    existing: set[str] = set()
    for root in (hf_data, extra):
        if root.is_dir():
            for p in root.rglob("*.mp4"):
                existing.add(p.stem)

    classes = json.loads(json_path.read_text(encoding="utf-8"))
    need: dict[str, str] = {}
    for c in classes:
        for inst in c.get("instances", []):
            vid = str(inst.get("video_id", "")).strip()
            if not vid or vid in existing:
                continue
            url = inst.get("url") or ""
            if vid not in need:
                need[vid] = url
    return need


def _is_youtube(url: str) -> bool:
    u = url.lower()
    return "youtube.com" in u or "youtu.be" in u


def _is_aslpro(url: str) -> bool:
    return "aslpro" in url.lower()


def _download_direct(url: str, dest: Path, chunk: int = 1024 * 1024) -> bool:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; capstone-wlasl/1.0)"}
    verify_ssl = os.environ.get("WLASL_HTTP_INSECURE", "").strip().lower() not in ("1", "true", "yes")
    if not verify_ssl:
        try:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass
    r = requests.get(url, headers=headers, stream=True, timeout=120, verify=verify_ssl)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for block in r.iter_content(chunk_size=chunk):
            if block:
                f.write(block)
    tmp.replace(dest)
    return True


def _append_ytdlp_env_extras(cmd: list[str], *, youtube_player_client: str | None = None) -> None:
    """YouTube PO token / extractor-args / extra CLI (see module docstring).

    If ``youtube_player_client`` is set (e.g. ``android``), use only that client line — avoids
    mixing with ``mweb`` PO token on fallback attempts.
    """
    ua = os.environ.get("YTDLP_USER_AGENT", "").strip()
    if ua:
        cmd.extend(["--user-agent", ua])

    if youtube_player_client:
        cmd.extend(["--extractor-args", f"youtube:player_client={youtube_player_client}"])
    else:
        po = os.environ.get("YOUTUBE_PO_TOKEN", "").strip()
        ext_raw = os.environ.get("YTDLP_EXTRACTOR_ARGS", "").strip()
        if po:
            cmd.extend(["--extractor-args", f"youtube:player_client=mweb;po_token={po}"])
        elif ext_raw:
            cmd.extend(["--extractor-args", ext_raw])

    extra = os.environ.get("YTDLP_EXTRA_ARGS", "").strip()
    if extra:
        cmd.extend(shlex.split(extra))


def _yt_dlp_run(cmd: list[str]) -> tuple[bool, str]:
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    tail = (r.stdout or "")[-2000:]
    ok = r.returncode == 0
    return ok, tail


def _download_youtube(url: str, dest_mp4: Path, cookies_from_browser: str | None = None) -> bool:
    """Try default formats, then ``-f best``, then Android inner client (helps *No video formats found*)."""
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    dest_mp4.unlink(missing_ok=True)

    if os.environ.get("YTDLP_NO_FORMAT_FALLBACK", "").strip().lower() in ("1", "true", "yes"):
        cmd = _build_ytdlp_cmd(url, dest_mp4, "bestvideo*+bestaudio/best", cookies_from_browser, youtube_player_client=None)
        ok, tail = _yt_dlp_run(cmd)
        if not ok or not dest_mp4.is_file():
            print(tail, file=sys.stderr)
        return ok and dest_mp4.is_file()

    attempts: list[tuple[str, str, str | None]] = [
        ("bestvideo*+bestaudio/best", "default", None),
        ("best", "fallback_best", None),
        ("best", "fallback_android", "android"),
    ]

    last_tail = ""
    for fmt, label, client in attempts:
        cmd = _build_ytdlp_cmd(url, dest_mp4, fmt, cookies_from_browser, youtube_player_client=client)
        ok, last_tail = _yt_dlp_run(cmd)
        if ok and dest_mp4.is_file():
            return True
        if label != "fallback_android":
            print(f"[yt-dlp] {label} failed, retrying…", file=sys.stderr)
    print(last_tail, file=sys.stderr)
    return False


def _build_ytdlp_cmd(
    url: str,
    dest_mp4: Path,
    format_spec: str,
    cookies_from_browser: str | None,
    *,
    youtube_player_client: str | None,
) -> list[str]:
    cmd = [
        "yt-dlp",
        "-q",
        "--no-warnings",
        "-f",
        format_spec,
        "--merge-output-format",
        "mp4",
        "-o",
        str(dest_mp4),
    ]
    ck = os.environ.get("YTDLP_COOKIES")
    if ck:
        cmd.extend(["--cookies", ck])
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    _append_ytdlp_env_extras(cmd, youtube_player_client=youtube_player_client)
    cmd.append(url)
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/capstone_data/wlasl"), help="WLASL data root")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Max number of videos to attempt")
    parser.add_argument("--hf-resync", action="store_true", help="Run snapshot_download on huggingface/ first")
    parser.add_argument("--youtube-only", action="store_true", help="Only download YouTube URLs")
    parser.add_argument("--skip-aslpro", action="store_true", default=True, help="Skip aslpro (Flash) URLs")
    parser.add_argument(
        "--sleep-min",
        type=float,
        default=None,
        help="Min delay between downloads (default: env YTDLP_SLEEP_MIN or 5.0; YouTube guest ~300/hour)",
    )
    parser.add_argument(
        "--sleep-max",
        type=float,
        default=None,
        help="Max delay between downloads (default: env YTDLP_SLEEP_MAX or 10.0)",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER",
        help="Pass to yt-dlp, e.g. chrome or edge (helps when YouTube asks for sign-in)",
    )
    parser.add_argument(
        "--youtube-first",
        action="store_true",
        help="Try YouTube URLs before direct HTTP (useful when many third-party .mp4 links are dead)",
    )
    parser.add_argument(
        "--skip-url-substring",
        action="append",
        default=[],
        metavar="SUB",
        help="Skip URLs containing this substring (repeatable). Example: --skip-url-substring handspeak.com",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="WLASL metadata JSON (default: WLASL_v0.3.source.json if present, else WLASL_v0.3.json)",
    )
    args = parser.parse_args()

    try:
        smin = (
            float(args.sleep_min)
            if args.sleep_min is not None
            else float(os.environ.get("YTDLP_SLEEP_MIN", "5").strip() or "5")
        )
    except ValueError:
        smin = 5.0
    try:
        smax = (
            float(args.sleep_max)
            if args.sleep_max is not None
            else float(os.environ.get("YTDLP_SLEEP_MAX", "10").strip() or "10")
        )
    except ValueError:
        smax = 10.0
    if smin > smax:
        smin, smax = smax, smin
    args.sleep_min, args.sleep_max = smin, smax

    root: Path = args.root
    json_path = _resolve_download_json_path(root, args.json)
    hf_dest = root / "huggingface"
    hf_data = hf_dest / "data"
    extra = root / "extra_videos"

    if not json_path.is_file():
        print(f"Missing JSON: {json_path}", file=sys.stderr)
        return 1
    if not hf_data.is_dir():
        print(f"Missing HF data dir: {hf_data}. Run pipelines/download_capstone_data.py first.", file=sys.stderr)
        return 1

    if args.hf_resync:
        _hf_resync(hf_dest)

    print(f"Using metadata: {json_path}", flush=True)
    print(
        f"Sleep between download attempts: {args.sleep_min:.1f}–{args.sleep_max:.1f}s "
        "(YouTube rate limits; lower with --sleep-min / --sleep-max if needed)",
        flush=True,
    )
    missing = _collect_missing(json_path, hf_data, extra)
    n_empty_url = sum(1 for u in missing.values() if not str(u or "").strip())
    print(f"Missing unique video_ids (not on disk under HF or extra_videos): {len(missing)}")
    print(f"  of which no URL in JSON (cannot download): {n_empty_url}")

    n_yt = sum(1 for u in missing.values() if _is_youtube(u))
    n_asl = sum(1 for u in missing.values() if _is_aslpro(u))
    n_direct = len(missing) - n_yt - n_asl
    print(f"  youtube: {n_yt}, direct/other: {n_direct}, aslpro (skipped by default): {n_asl}")

    if args.dry_run:
        for i, (vid, url) in enumerate(sorted(missing.items(), key=lambda x: x[0])):
            if args.limit is not None and i >= args.limit:
                break
            print(vid, url[:100] if url else "")
        return 0

    # Group by URL: many JSON instances share the same YouTube (or direct) URL with different video_id.
    by_url: dict[str, list[str]] = defaultdict(list)
    for vid, url in missing.items():
        if not url:
            continue
        if args.skip_aslpro and _is_aslpro(url):
            continue
        if args.youtube_only and not _is_youtube(url):
            continue
        by_url[url].append(vid)

    # Default: direct HTTP first. Use --youtube-first when many static hosts return 404 (e.g. old handspeak paths).
    if args.youtube_first:
        urls_sorted = sorted(by_url.keys(), key=lambda u: (not _is_youtube(u), u))
    else:
        urls_sorted = sorted(by_url.keys(), key=lambda u: (_is_youtube(u), u))
    skip_sub = [s for s in (args.skip_url_substring or []) if s]

    attempted = 0
    ok_files = 0
    ok_copies = 0
    fail = 0
    skip = 0

    for url in urls_sorted:
        if skip_sub and any(sub in url for sub in skip_sub):
            continue
        if args.limit is not None and attempted >= args.limit:
            break
        vids = sorted(by_url[url])
        primary = vids[0]
        dest_primary = extra / f"{primary}.mp4"

        if all((extra / f"{v}.mp4").is_file() for v in vids):
            skip += len(vids)
            continue

        if dest_primary.is_file():
            for v in vids[1:]:
                d = extra / f"{v}.mp4"
                if not d.is_file():
                    try:
                        shutil.copy2(dest_primary, d)
                        ok_copies += 1
                    except OSError as e:
                        print(f"  copy fail {primary} -> {v}: {e}", file=sys.stderr)
                        fail += 1
            continue

        attempted += 1
        print(f"[{attempted}] url -> {len(vids)} video_id(s), first={primary} ...", flush=True)

        try:
            if _is_youtube(url):
                if not _download_youtube(url, dest_primary, cookies_from_browser=args.cookies_from_browser):
                    fail += 1
                    continue
            else:
                _download_direct(url, dest_primary)
            ok_files += 1
            for v in vids[1:]:
                d = extra / f"{v}.mp4"
                if not d.is_file():
                    shutil.copy2(dest_primary, d)
                    ok_copies += 1
        except Exception as e:
            print(f"  ERROR {primary}: {e}", file=sys.stderr)
            fail += 1
            part = dest_primary.with_suffix(dest_primary.suffix + ".part")
            part.unlink(missing_ok=True)

        time.sleep(random.uniform(args.sleep_min, args.sleep_max))

    print(f"Done. downloaded={ok_files} copied={ok_copies} fail={fail} skip_existing={skip} urls_attempted={attempted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
