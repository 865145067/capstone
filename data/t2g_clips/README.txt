Lexicon-based Text->Gesture uses short word-level .mp4 files in this folder.

Shipped placeholders (solid color, 1s, 320x240): hello.mp4, i.mp4, you.mp4, thank.mp4
— enough for configs/repro_sentences.txt and a live demo. Replace with real sign clips when available.

To regenerate placeholders after deleting files:
  python pipelines/build_t2g_placeholder_clips.py

Flow:
1) Add or replace .mp4 clips here
2) Map tokens in configs/t2g_lexicon.sample.json (token -> filename)
3) generation_config.yaml: t2g_backend: lexicon_video, t2g_clips_root pointing here
