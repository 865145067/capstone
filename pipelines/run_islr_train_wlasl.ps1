# Train isolated sign recognition (WLASL subset) for webcam ISLR — run from repo package root:
#   cd D:\capstone\capstone
#   powershell -ExecutionPolicy Bypass -File pipelines\run_islr_train_wlasl.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

# If gesture_config.yaml data_root points to asl_citizen, train_gesture auto-uses D:/capstone_data/wlasl for --dataset-name wlasl.
python pipelines/train_gesture.py `
  --dataset-name wlasl `
  --data-root D:/capstone_data/wlasl `
  --model-name cnn_lstm `
  --epochs 8 `
  --batch-size 4 `
  --top-k-classes 100 `
  --max-train-samples 1200 `
  --max-val-samples 300 `
  --sequence-length 16 `
  --input-size 128 `
  --run-name wlasl100_capstone

Write-Host "Checkpoint under artifacts/checkpoints/gesture/ — set configs/webcam_g2t.yaml islr_checkpoint + enabled: true"
