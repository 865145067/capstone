from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=_ROOT)


def _run_optional(cmd: list[str], step_name: str) -> None:
    print(" ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=_ROOT)
    except subprocess.CalledProcessError as exc:
        print(f"[warn] optional step failed ({step_name}): {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["wlasl100", "wlasl300"], default="wlasl100")
    parser.add_argument(
        "--model-name",
        choices=["cnn_lstm", "video_transformer", "pretrained_resnet_lstm", "videomae_hf"],
        default="videomae_hf",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--max-train-samples", type=int, default=1200)
    parser.add_argument("--max-val-samples", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--eval-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-confusion", action="store_true")
    parser.add_argument("--write-config-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.preset == "wlasl100":
        top_k_classes = 100
        batch_size = 4
        seq = 16
        size = 128
        epochs = args.epochs or 8
    else:
        top_k_classes = 300
        batch_size = 2
        seq = 16
        size = 128
        epochs = args.epochs or 10

    run_name = args.run_name.strip() or f"{args.preset}_e{epochs}"
    ckpt = _ROOT / "artifacts" / "checkpoints" / "gesture" / f"gesture_{args.model_name}_{run_name}.pt"
    eval_json = _ROOT / "artifacts" / "reports" / "gesture" / f"{run_name}_val.json"
    confusion_csv = _ROOT / "artifacts" / "reports" / "gesture" / f"{run_name}_confusion.csv"

    train_cmd = [
        sys.executable,
        "pipelines/train_gesture.py",
        "--model-name",
        args.model_name,
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--top-k-classes",
        str(top_k_classes),
        "--max-train-samples",
        str(args.max_train_samples),
        "--max-val-samples",
        str(args.max_val_samples),
        "--sequence-length",
        str(seq),
        "--input-size",
        str(size),
        "--run-name",
        run_name,
        "--seed",
        str(args.seed),
    ]
    _run(train_cmd)

    eval_cmd = [
        sys.executable,
        "evaluation/gesture_eval.py",
        "--split",
        "val",
        "--max-samples",
        str(args.eval_samples),
        "--top-k",
        str(args.top_k),
        "--top-k-classes",
        str(top_k_classes),
        "--checkpoint-path",
        str(ckpt),
        "--model-name",
        args.model_name,
        "--save-json",
        str(eval_json),
        "--save-confusion-csv",
        str(confusion_csv),
    ]
    _run(eval_cmd)

    print(f"Done. checkpoint={ckpt}")
    print(f"Done. eval_report={eval_json}")
    print(f"Done. confusion_csv={confusion_csv}")

    if args.plot_confusion:
        confusion_png = _ROOT / "artifacts" / "reports" / "gesture" / f"{run_name}_confusion.png"
        plot_cmd = [
            sys.executable,
            "evaluation/plot_gesture_confusion.py",
            "--confusion-csv",
            str(confusion_csv),
            "--output-png",
            str(confusion_png),
            "--top-n",
            "30",
            "--normalize",
        ]
        _run_optional(plot_cmd, "plot_confusion")
        if confusion_png.is_file():
            print(f"Done. confusion_png={confusion_png}")

    if args.write_config_checkpoint:
        cfg_path = _ROOT / "configs" / "gesture_config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        rel_ckpt = ckpt.relative_to(_ROOT) if ckpt.is_absolute() else ckpt
        cfg["checkpoint_path"] = str(rel_ckpt).replace("\\", "/")
        cfg["model_name"] = args.model_name
        cfg["inference_mode"] = "model"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)
        print(f"Updated gesture config checkpoint: {cfg_path}")


if __name__ == "__main__":
    main()
