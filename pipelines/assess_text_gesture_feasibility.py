from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SSVP_REPO = Path("D:/capstone_data/third_party/ssvp_slt")
REPORT_PATH = ROOT / "artifacts" / "reports" / "text_gesture_feasibility.json"


@dataclass
class Candidate:
    name: str
    direction: str
    status: str
    score: int
    reason: str
    next_action: str


def _check_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def _check_wsl() -> tuple[bool, str]:
    try:
        r = subprocess.run(
            ["wsl", "-l", "-v"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=15,
            check=False,
        )
        ok = r.returncode == 0
        return ok, (r.stdout or "").strip()[:500]
    except Exception as e:
        return False, str(e)


def _renderer_is_placeholder() -> bool:
    p = ROOT / "models" / "generation" / "pose_renderer.py"
    if not p.is_file():
        return True
    txt = p.read_text(encoding="utf-8", errors="ignore")
    return "Placeholder renderer" in txt or "p.write_bytes(b\"\")" in txt


def _build_candidates() -> list[Candidate]:
    is_windows = platform.system().lower().startswith("win")
    wsl_ok, _ = _check_wsl()
    ssvp_ok = SSVP_REPO.is_dir()
    placeholder_renderer = _renderer_is_placeholder()

    out: list[Candidate] = []

    # Gesture -> Text
    if ssvp_ok and (not is_windows or wsl_ok):
        out.append(
            Candidate(
                name="SSVP-SLT",
                direction="gesture->text",
                status="go",
                score=9,
                reason="Repo ready; environment path is viable for How2Sign-style SLT.",
                next_action="Prepare Linux/WSL env and run official translation eval pipeline.",
            )
        )
    elif ssvp_ok and is_windows and not wsl_ok:
        out.append(
            Candidate(
                name="SSVP-SLT",
                direction="gesture->text",
                status="blocked",
                score=5,
                reason="Repo exists, but current Windows host has no WSL/Linux runtime.",
                next_action="Install WSL2 Ubuntu, then install upstream deps and run translation/README.",
            )
        )
    else:
        out.append(
            Candidate(
                name="SSVP-SLT",
                direction="gesture->text",
                status="setup_needed",
                score=4,
                reason="SSVP repo not found in expected path.",
                next_action="Run pipelines/setup_ssvp_slt.py, then provision Linux runtime.",
            )
        )

    # Text -> Gesture
    if placeholder_renderer:
        out.append(
            Candidate(
                name="Current text_to_pose_baseline",
                direction="text->gesture",
                status="blocked",
                score=2,
                reason="Current renderer is placeholder and does not generate real sign videos.",
                next_action="Replace renderer/backend with reproducible T2G baseline on a fixed vocabulary set.",
            )
        )
    else:
        out.append(
            Candidate(
                name="Current text_to_pose_baseline",
                direction="text->gesture",
                status="go",
                score=6,
                reason="Renderer is not placeholder; pipeline can produce materialized outputs.",
                next_action="Benchmark on a fixed sentence set aligned with the G2T dataset split.",
            )
        )

    out.append(
        Candidate(
            name="Signspeech",
            direction="text->gesture",
            status="conditional",
            score=7,
            reason="Good prototype fit for fixed English->ASL phrase/video mapping, but depends on curated clip inventory.",
            next_action="Build a controlled ASL clip dictionary and map evaluation sentences to covered tokens.",
        )
    )

    out.append(
        Candidate(
            name="sign-language-translator",
            direction="text->gesture",
            status="conditional",
            score=6,
            reason="Framework is practical, but not a turnkey ASL neural model and may conflict with current env deps.",
            next_action="Run it in an isolated virtual env and use as modular backend only.",
        )
    )

    return out


def main() -> int:
    py_pkgs = {}
    for pkg in ("whisper", "openai", "pyttsx3", "gradio"):
        try:
            __import__(pkg)
            py_pkgs[pkg] = True
        except Exception:
            py_pkgs[pkg] = False

    wsl_ok, wsl_info = _check_wsl()
    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "checks": {
            "ffmpeg_in_path": _check_cmd("ffmpeg"),
            "wsl_available": wsl_ok,
            "wsl_info": wsl_info,
            "ssvp_repo_exists": SSVP_REPO.is_dir(),
            "python_packages": py_pkgs,
            "renderer_placeholder": _renderer_is_placeholder(),
        },
        "candidates": [asdict(x) for x in _build_candidates()],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ok] report saved: {REPORT_PATH}")
    for c in report["candidates"]:
        print(f"- {c['direction']}: {c['name']} | {c['status']} | score={c['score']}")
        print(f"  reason: {c['reason']}")
        print(f"  next : {c['next_action']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

