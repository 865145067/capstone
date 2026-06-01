# Multimodal Speech-Gesture Capstone

First runnable scaffold for a multimodal communication system.

## Quick start

1. Install dependencies:
   - `pip install -r requirements.txt`
   - Optional: install [FFmpeg](https://ffmpeg.org/) and add it to `PATH` so Whisper can decode MP3/M4A and other formats. WAV often works without it.
   - Speech-to-text uses **OpenAI Whisper** (`configs/speech_config.yaml`: `model_name`, `language`). The first run downloads the chosen model weights.

2. Phase 0 — verify environment (from the project root that contains `main.py`):
   - `python pipelines/phase0_smoke_test.py`
   - Confirms YAML configs load and `artifacts/` + `artifacts/exports/` exist.

2b. **Download the thesis-sized dataset subset** — choose a local data root on your machine (for example `~/capstone_data`, `/data/capstone_data`, or `D:/capstone_data`) and replace `<CAPSTONE_DATA_ROOT>` below:
   - `pip install -r requirements.txt`
   - `python pipelines/download_capstone_data.py --root <CAPSTONE_DATA_ROOT>`
   - Requires **Git** in `PATH` for shallow clones; first run may take a long time (~7 GB LibriSpeech + HF snapshot).
   - **Watch progress in a second terminal** (read-only; does not affect the downloader): `python pipelines/monitor_download_progress.py --root <CAPSTONE_DATA_ROOT>`
   - Auto-exit when the download script finishes: `python pipelines/monitor_download_progress.py --root <CAPSTONE_DATA_ROOT> --wait`
   - After the download finishes, update the project configs so every local `data_root` / dataset path points to your chosen `<CAPSTONE_DATA_ROOT>` instead of the author's machine-specific paths.

3. Run API server:
   - `python main.py` (host/port from `configs/runtime_config.yaml`: `api_host`, `api_port`)
4. Open docs:
   - `http://127.0.0.1:8000/docs` (Swagger UI assets are served from `static/swagger-ui/` so the page works when public CDNs are blocked)
   - Alternative: `http://127.0.0.1:8000/redoc`
5. (Optional) Run Gradio demo:
   - `python app/gradio_app.py` (host/port: `gradio_host`, `gradio_port` in `runtime_config.yaml`)

## Configuration (Phase 0)

| File | Purpose |
|------|---------|
| `configs/runtime_config.yaml` | API/Gradio bind addresses, `artifacts_dir`, optional `data_root`, default `gesture_dataset` |
| `configs/speech_config.yaml` | Whisper `model_name`, `language`, `device`, optional `checkpoint_path` for future custom ASR |
| `configs/gesture_config.yaml` | `dataset_name` (`aslcitizen` / `wlasl` / `msasl`), `data_root`, `checkpoint_path`, training hyperparameters |
| `configs/generation_config.yaml` | `data_root`, `checkpoint_path`, text/pose limits |

**Important for other machines:** the sample config files in this repo were developed on one local environment, so any absolute dataset paths must be changed to paths that exist on your own machine before running training or demos.

**Minimum success criteria (for thesis experiments):** speech — Whisper produces a sensible transcript on a short test clip; gesture — after model integration, report accuracy on a held-out split; generation — after integration, a playable video under `artifacts/exports/`. Default isolated-sign dataset target: **ASL Citizen** (set `gesture_config.data_root` when data is downloaded).

## Implemented in this scaffold

- API routes for gesture, speech, generation, and session health.
- Router/controller that centralizes multimodal flow selection.
- Speech service: real Whisper inference; gesture/generation still placeholders.
- Basic config files and training/evaluation pipeline stubs.

## Next step

Replace placeholder methods in `services/` with real model inference and data pipelines (Phase 1: gesture recognition).

## Text <-> Gesture Repro (current plan)

- Feasibility check (SSVP + T2G backend status):
  - `python pipelines/assess_text_gesture_feasibility.py`
  - Writes `artifacts/reports/text_gesture_feasibility.json`
- SSVP WSL setup guide generator:
  - `python pipelines/setup_ssvp_wsl.py`
  - Writes `artifacts/reports/ssvp_wsl_setup_plan.txt`
- T2G reproducibility run on fixed sentences:
  - Put sign clips under `data/t2g_clips/`
  - Map token -> clip in `configs/t2g_lexicon.sample.json`
  - Run: `python pipelines/run_text_gesture_repro.py`
  - Writes `artifacts/reports/t2g_repro_report.json`
- T2G lexicon coverage report:
  - `python pipelines/t2g_lexicon_coverage.py`
  - Writes `artifacts/reports/t2g_lexicon_coverage.json` (missing tokens per sentence)
- Review the generated JSON reports under `artifacts/reports/` for reproducibility status and missing-token details.

## SSVP-SLT on WSL (gesture → text)

- One-shot bootstrap (inside **Ubuntu WSL**, from this repo root): `bash pipelines/bootstrap_ssvp_wsl.sh`
- Or read the session notes: `artifacts/reports/ssvp_wsl_install_summary.txt`
- After bootstrap: `conda activate ssvp_clean` then `cd ~/ssvp_slt && python tests/test_env.py`

## Gesture Training and Eval (Phase 1)

- Single training run (WLASL100-style):
  - `python pipelines/train_gesture.py --epochs 8 --batch-size 4 --top-k-classes 100 --max-train-samples 1200 --max-val-samples 300 --sequence-length 16 --input-size 128 --run-name wlasl100_stage1`
- Single training run (Video Transformer, WLASL100-style):
  - `python pipelines/train_gesture.py --model-name video_transformer --epochs 8 --batch-size 2 --top-k-classes 100 --max-train-samples 1200 --max-val-samples 300 --sequence-length 16 --input-size 128 --run-name wlasl100_vit_stage1`
- Evaluate a checkpoint:
  - `python evaluation/gesture_eval.py --split val --max-samples 300 --top-k 5 --top-k-classes 100 --checkpoint-path artifacts/checkpoints/gesture/gesture_cnn_lstm_wlasl100_stage1.pt --model-name cnn_lstm --save-json artifacts/reports/gesture/wlasl100_stage1_val.json --save-confusion-csv artifacts/reports/gesture/wlasl100_stage1_confusion.csv`
- One-command preset (train + eval):
  - `python pipelines/run_gesture_experiment.py --preset wlasl100 --model-name cnn_lstm`
  - `python pipelines/run_gesture_experiment.py --preset wlasl300 --model-name video_transformer`
  - Add confusion plot + update runtime checkpoint config:
    - `python pipelines/run_gesture_experiment.py --preset wlasl100 --model-name cnn_lstm --plot-confusion --write-config-checkpoint`

Trainer reproducibility and logs:
- `pipelines/train_gesture.py` supports `--seed`, `--val-top-k`, and `--save-best-by {top1,topk}`.
- Per-epoch CSV is written to `artifacts/reports/gesture/*_train_log.csv`.

Result aggregation:
- Summarize all `*_val.json` reports to one table:
  - `python pipelines/summarize_gesture_runs.py --reports-dir artifacts/reports/gesture --output-csv artifacts/reports/gesture/summary.csv`
