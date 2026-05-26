from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SSVP_REPO = Path("D:/capstone_data/third_party/ssvp_slt")
OUT = ROOT / "artifacts" / "reports" / "ssvp_wsl_setup_plan.txt"


def _run_wsl_list() -> tuple[bool, str]:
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
        return r.returncode == 0, (r.stdout or "").strip()
    except Exception as e:
        return False, str(e)


def main() -> int:
    is_windows = platform.system().lower().startswith("win")
    has_git = shutil.which("git") is not None
    wsl_ok, wsl_info = _run_wsl_list()
    repo_ok = SSVP_REPO.is_dir()

    lines: list[str] = []
    lines.append("SSVP WSL setup plan")
    lines.append("=" * 60)
    lines.append(f"Windows host      : {is_windows}")
    lines.append(f"Git available     : {has_git}")
    lines.append(f"WSL available     : {wsl_ok}")
    lines.append(f"SSVP repo exists  : {repo_ok} ({SSVP_REPO})")
    lines.append("")
    lines.append("Current WSL status output:")
    lines.append(wsl_info or "<none>")
    lines.append("")

    if not wsl_ok:
        lines.append("[Step 1] Install WSL2 + Ubuntu")
        lines.append("  powershell (admin): wsl --install -d Ubuntu")
        lines.append("  reboot if prompted, then run Ubuntu once and create linux user")
        lines.append("")
    else:
        lines.append("[Step 1] WSL already available - skip installation")
        lines.append("")

    lines.append("[Step 2] Prepare Linux env (inside Ubuntu)")
    lines.append("  sudo apt update && sudo apt install -y git build-essential ffmpeg")
    lines.append("  # install conda/mamba if needed, then follow upstream INSTALL.md")
    lines.append("")
    lines.append("[Step 3] Enter SSVP repo from WSL")
    lines.append("  cd /mnt/d/capstone_data/third_party/ssvp_slt")
    lines.append("  # follow INSTALL.md + translation/README.md exactly")
    lines.append("")
    lines.append("[Step 4] Run quick smoke (after env ready)")
    lines.append("  python -c \"import torch; print(torch.__version__)\"")
    lines.append("  # then run translation eval/train commands from upstream README")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

