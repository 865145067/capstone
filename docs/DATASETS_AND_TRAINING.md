# Datasets and training (T2G expansion + real-video G2T)

## Current text→gesture scope (this machine)

Configured in `configs/generation_config.yaml` (defaults below):

| Setting | Value | Approx. clips |
|--------|--------|----------------|
| **Default** | `dm70_demo_300` manifest + `dm70_demo_300/videos` | **300** train rows (same DailyMoth news captions, more than `dm70_demo_200`) |
| **Full blurred train** (optional) | `dailymoth/dailymoth-70h/blurred_clips/manifests/train.tsv` + `.../blurred_clips/videos` | **~41k** (uncomment in yaml; slower to load) |

Verify anytime:

```bash
cd D:/capstone/capstone
python pipelines/report_t2g_manifest.py
```

## What you already have under `D:/capstone_data`

| Asset | Role |
|--------|------|
| **DailyMoth / dm70** (`dm70_demo_200`, **`dm70_demo_300`**, `dailymoth-70h`, …) | **Text→gesture retrieval**: English captions + RGB clips. More rows = better retrieval coverage. |
| **SSVP features** (`.pt`) + **SignT5 checkpoint** | **Gesture→text (English)** via WSL: neural translation from features — not raw RGB end-to-end. |
| **WLASL** | **Isolated SLR**: fixed gloss vocabulary; good for training a **word-classifier** on cropped sign clips. |
| **ASL Citizen** | Same idea as WLASL; large vocabulary; project already wires `aslcitizen` in `gesture_config.yaml`. |
| **How2Sign** | Continuous signing + English; used for **text→pose** generation scaffolding, not the main G2T path here. |

## Recommendation (short)

1. **Expand text→gesture (retrieval)**  
   Merge more DailyMoth-style TSV manifests into one file and point `generation_config.yaml` at it:

   ```bash
   cd D:/capstone/capstone
   python pipelines/merge_t2g_manifests.py --out D:/capstone_data/t2g_merged/train.tsv ^
     --videos-root D:/capstone_data/dm70_demo_200/videos ^
     D:/capstone_data/dm70_demo_200/manifests/train.tsv
   ```

   Add more input TSV paths when you have extra batches (same three-column format).  
   Set `t2g_retrieval_manifest` / `t2g_retrieval_videos_root` to roots that actually contain the merged videos.

2. **“Real webcam” recognition (trainable, feasible for a term project)**  
   Use **WLASL** or **ASL Citizen** + `pipelines/train_gesture.py` to train an **ISLR** model (gloss labels).  
   This is **not** open-vocabulary English sentences; it predicts **which sign word** (gloss) appears in the clip.

   Example (WLASL subset, after data is laid out as in `datasets/wlasl_dataset.py`):

   ```bash
   python pipelines/train_gesture.py --dataset-name wlasl --model-name cnn_lstm ^
     --epochs 8 --batch-size 4 --top-k-classes 100 --max-train-samples 1200 --max-val-samples 300 ^
     --sequence-length 16 --input-size 128 --run-name wlasl100_webcam_demo
   ```

3. **Hook the trained checkpoint to Gradio**  
   Edit `configs/webcam_g2t.yaml`:

   ```yaml
   enabled: true
   islr_checkpoint: D:/capstone/capstone/artifacts/checkpoints/gesture/gesture_cnn_lstm_wlasl100_webcam_demo.pt
   islr_model_name: cnn_lstm
   ```

   The Webcam tab will then show **Top-1 gloss** and top-k candidates when manifest/SSVP paths fail.

4. **Full English sentence G2T (harder)**  
   Continue the **SSVP** path: extract features for your clips, set `translation_checkpoint`, use `prefer_gpu_wsl` — or follow upstream SSVP-SLT training. Training **continuous SLRT from RGB** from scratch is a separate research-scale effort.

## Files touched by this work

- `pipelines/merge_t2g_manifests.py` — merge TSV manifests for T2G.
- `configs/webcam_g2t.yaml` — optional ISLR checkpoint for webcam uploads.
- `services/webcam_g2t.py` — calls `GestureService` with `skip_g2t_backend=True` when ISLR is enabled.
