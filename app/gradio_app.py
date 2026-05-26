import gradio as gr
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

_APP_ROOT = Path(__file__).resolve().parents[1]
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

_APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --paper: #f4efe6;
  --mist: #f8f5ef;
  --ink: #162432;
  --muted: #506173;
  --accent: #c55a2d;
  --accent-2: #2d6f73;
  --panel: rgba(255, 252, 246, 0.78);
  --stroke: rgba(22, 36, 50, 0.10);
  --shadow: 0 24px 60px rgba(22, 36, 50, 0.12);
}

body, .gradio-container {
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--ink) !important;
  background:
    radial-gradient(circle at top left, rgba(197, 90, 45, 0.18), transparent 28%),
    radial-gradient(circle at top right, rgba(45, 111, 115, 0.16), transparent 24%),
    linear-gradient(180deg, #fbf8f3 0%, #f0e8dc 100%) !important;
}

html, body {
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
}

.gradio-container {
  max-width: none !important;
  width: 100vw !important;
  margin: 0 !important;
  padding: 24px 20px 40px !important;
  box-sizing: border-box !important;
}

.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
  max-width: none !important;
  width: 100% !important;
  margin: 0 !important;
}

.hero-shell {
  margin-bottom: 18px;
  padding: 28px 30px 24px;
  border: 1px solid rgba(22, 36, 50, 0.08);
  border-radius: 28px;
  background:
    linear-gradient(135deg, rgba(255, 251, 244, 0.96), rgba(244, 239, 230, 0.84)),
    linear-gradient(120deg, rgba(197, 90, 45, 0.14), rgba(45, 111, 115, 0.08));
  box-shadow: var(--shadow);
}

.hero-kicker {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--accent-2);
  margin-bottom: 10px;
}

.hero-shell h1 {
  margin: 0 0 10px;
  font-size: 42px;
  line-height: 1.05;
}

.hero-shell p {
  margin: 0;
  max-width: 900px;
  font-size: 16px;
  line-height: 1.65;
  color: var(--muted);
}

.metric-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin: 16px 0 20px;
}

.metric-pill {
  padding: 14px 16px;
  border-radius: 18px;
  background: rgba(255, 251, 244, 0.76);
  border: 1px solid rgba(22, 36, 50, 0.08);
  box-shadow: 0 10px 28px rgba(22, 36, 50, 0.06);
}

.metric-pill span {
  display: block;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 6px;
}

.metric-pill strong {
  font-size: 16px;
  color: var(--ink);
}

.soft-card {
  padding: 6px 8px !important;
  background: rgba(255, 251, 244, 0.76) !important;
  border: 1px solid var(--stroke) !important;
  box-shadow: 0 10px 28px rgba(22, 36, 50, 0.06);
}

.status-strip textarea,
.status-strip input,
.soft-card,
.soft-card > div,
.gradio-container .block,
.gradio-container .form {
  border-radius: 20px !important;
}

.status-strip,
.gradio-container .block,
.gradio-container .form,
.gradio-container .tabs,
.gradio-container .tabitem {
  background: var(--panel) !important;
  border: 1px solid var(--stroke) !important;
  box-shadow: 0 14px 34px rgba(22, 36, 50, 0.07);
}

.gradio-container .tabs {
  padding: 10px;
}

.gradio-container .tab-nav button {
  border-radius: 999px !important;
  font-weight: 600 !important;
}

.gradio-container button.primary,
.gradio-container button[variant='primary'] {
  background: linear-gradient(135deg, #c55a2d, #de7b3b) !important;
  color: white !important;
  border: none !important;
  box-shadow: 0 12px 26px rgba(197, 90, 45, 0.28) !important;
}

.gradio-container button:not(.primary) {
  border-color: rgba(22, 36, 50, 0.14) !important;
}

.gradio-container textarea,
.gradio-container input,
.gradio-container select {
  font-family: 'Space Grotesk', sans-serif !important;
}

@media (max-width: 900px) {
  .hero-shell {
    padding: 22px 18px 20px;
  }
  .hero-shell h1 {
    font-size: 32px;
  }
}
"""


def _load_env() -> None:
    """Load `.env` from repo root so OPENAI_API_KEY etc. apply without manual export."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    here = Path(__file__).resolve()
    # app/gradio_app.py -> package root (鈥?capstone/capstone)
    pkg = here.parents[1]
    repo = pkg.parent
    for p in (repo / ".env", pkg / ".env"):
        if p.is_file():
            load_dotenv(p, override=False)
    load_dotenv(override=False)


_load_env()

from controllers.multimodal_router import MultimodalRouter
from services.speech_service import SpeechService
from services.tts_service import TTSService
from utils.config_loader import load_config
from utils.t2g_paths import get_t2g_retrieval_paths

import numpy as np

router = MultimodalRouter()
speech_service = SpeechService()
tts_service = TTSService()
_GESTURE_BACKENDS = ["wlasl_rule_rerank", "ssvp_manifest", "ssvp_wsl", "legacy"]


def _sample_dm70_demo_video_paths() -> list[str]:
    try:
        from services.t2g_retrieval_service import T2GRetrievalIndex

        m, v = get_t2g_retrieval_paths()
        if not m.is_file():
            return []
        return T2GRetrievalIndex(m, v).sample_paths(30)
    except Exception:
        return []


def _sample_wlasl_demo_video_paths() -> list[str]:
    try:
        from datasets.wlasl_dataset import WLASLDataset

        ds = WLASLDataset(
            split="test",
            top_k=30,
            return_frames=False,
            sequence_length=16,
            input_size=160,
        )
        out: list[str] = []
        for row in ds.samples:
            path = str(row["video_path"])
            if path not in out:
                out.append(path)
            if len(out) >= 30:
                break
        return out
    except Exception:
        return []


_DM70_SAMPLE_VIDEOS = _sample_dm70_demo_video_paths()
_WLASL_SAMPLE_VIDEOS = _sample_wlasl_demo_video_paths()


def _gesture_backend_help(gesture_backend: str) -> str:
    backend = (gesture_backend or "wlasl_rule_rerank").strip().lower()
    if backend == "wlasl_rule_rerank":
        return (
            "**Backend:** `wlasl_rule_rerank`  \n"
            "Uses the trained WLASL30 `holisticfocusv2 + lr_gate rerank` pipeline.  \n"
            "Official split result: `70.59%` top-1 on the curated 30-class benchmark.  \n"
            "The first run may take longer because the cached classifiers are fitted in memory."
        )
    if backend == "legacy":
        return (
            "**Backend:** `legacy`  \n"
            "Uses the older lookup / RGB baseline path from `gesture_config.yaml`.  \n"
            "This is kept for comparison and fallback."
        )
    if backend == "ssvp_wsl":
        return (
            "**Backend:** `ssvp_wsl`  \n"
            "Uses the WSL-based SignT5 translation path when matching `.pt` features and checkpoints exist."
        )
    return (
        "**Backend:** `ssvp_manifest`  \n"
        "Reads the paired English caption from the DailyMoth demo manifest.  \n"
        "Useful as a reproducible caption baseline."
    )


def _gesture_sample_videos(gesture_backend: str) -> list[str]:
    backend = (gesture_backend or "wlasl_rule_rerank").strip().lower()
    if backend in {"wlasl_rule_rerank", "legacy"}:
        return _WLASL_SAMPLE_VIDEOS or _DM70_SAMPLE_VIDEOS
    return _DM70_SAMPLE_VIDEOS or _WLASL_SAMPLE_VIDEOS


def _gesture_picker_label(gesture_backend: str) -> str:
    backend = (gesture_backend or "wlasl_rule_rerank").strip().lower()
    if backend in {"wlasl_rule_rerank", "legacy"}:
        return "Sample clip selector: WLASL test set"
    return "Sample clip selector: DailyMoth demo set"


def _update_gesture_picker(gesture_backend: str):
    samples = _gesture_sample_videos(gesture_backend)
    value = samples[0] if samples else ""
    preview = value if value and Path(value).is_file() else None
    choices = samples if samples else ["(no local samples found)"]
    return (
        gr.update(choices=choices, value=value, label=_gesture_picker_label(gesture_backend)),
        value,
        preview,
        _gesture_backend_help(gesture_backend),
    )


def _openai_env_status() -> str:
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    base = os.environ.get("OPENAI_BASE_URL", "").strip() or os.environ.get("OPENAI_API_BASE", "").strip()
    if k:
        tail = k[-4:] if len(k) >= 4 else "****"
        return (
            f"OpenAI-compatible API is configured. `OPENAI_API_KEY` is loaded (ends with `{tail}`)."
            + (f" Custom base URL: `{base}`." if base else " Using the default API base URL.")
        )
    return (
        "OpenAI-compatible API is not configured yet. Add `OPENAI_API_KEY=...` to "
        "`D:/capstone/.env` or the project `.env`, then restart the app. Without it, "
        "LLM sentence splitting falls back to rules and OpenAI TTS falls back to the local engine."
    )


def run_gesture_to_text(source_path: str, return_speech: bool, gesture_backend: str, top_k: int):
    text, speech_path, top_candidates, meta = router.gesture_to_text_or_speech(
        source_path,
        return_speech,
        top_k=int(top_k),
        gesture_backend=gesture_backend,
    )
    return text, (speech_path or ""), ", ".join(top_candidates or []), meta or ""


def run_speech_to_text(source_path: str):
    return router.speech_to_text(source_path)


def run_text_to_gesture(text: str, t2g_mode: str):
    """Return (video_filepath_for_player, details_or_error). Paths are not shown separately in the UI."""
    try:
        path = router.text_to_gesture(text, t2g_backend=t2g_mode)
        detail = router.last_text_to_gesture_detail()
        if path and Path(path).is_file():
            return path, detail or ""
        return None, detail or "No output file."
    except Exception as e:
        return None, str(e)


def run_text_to_speech(text: str, tts_provider: str, use_openai_streaming: bool):
    try:
        prov = (tts_provider or "openai").strip().lower()
        out_path = tts_service.synthesize(
            text,
            provider=prov,
            use_streaming_http=bool(use_openai_streaming) and prov == "openai",
        )
        backend = tts_service.get_last_backend()
        return out_path, out_path, backend
    except Exception as e:
        return None, "", f"[error] {e}"


def run_webcam_g2t(video_file, gesture_backend: str, top_k: int):
    try:
        from services.webcam_g2t import process_webcam_recording

        if not video_file:
            return "", "Record or upload a short clip first."
        path = video_file if isinstance(video_file, str) else str(video_file)
        return process_webcam_recording(path, gesture_backend=gesture_backend, top_k=int(top_k))
    except Exception as e:
        return "", str(e)


def run_t2g_reports(sentences_path: str, lexicon_path: str):
    root = Path(__file__).resolve().parents[1]
    py = sys.executable
    sentences = Path(sentences_path) if (sentences_path or "").strip() else (root / "configs" / "repro_sentences.txt")
    lexicon = Path(lexicon_path) if (lexicon_path or "").strip() else (root / "configs" / "t2g_lexicon.sample.json")
    if not sentences.is_file():
        raise FileNotFoundError(f"Sentences file not found: {sentences}")
    if not lexicon.is_file():
        raise FileNotFoundError(f"Lexicon file not found: {lexicon}")

    cov_json = root / "artifacts" / "reports" / "t2g_lexicon_coverage.json"
    repro_json = root / "artifacts" / "reports" / "t2g_repro_report.json"

    cov_cmd = [
        py,
        str(root / "pipelines" / "t2g_lexicon_coverage.py"),
        "--sentences",
        str(sentences),
        "--lexicon",
        str(lexicon),
        "--output-json",
        str(cov_json),
    ]
    repro_cmd = [
        py,
        str(root / "pipelines" / "run_text_gesture_repro.py"),
        "--sentences",
        str(sentences),
        "--output-json",
        str(repro_json),
    ]

    r1 = subprocess.run(cov_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    r2 = subprocess.run(repro_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    cov = json.loads(cov_json.read_text(encoding="utf-8")) if cov_json.is_file() else {}
    repro = json.loads(repro_json.read_text(encoding="utf-8")) if repro_json.is_file() else {}

    coverage_rate = float(cov.get("coverage_rate", 0.0))
    success_rate = float(repro.get("success_rate", 0.0))
    status = "PASS" if coverage_rate >= 0.8 and success_rate >= 0.8 else "FAIL"

    missing = cov.get("missing_token_counts", {})
    missing_top = ", ".join([f"{k}:{v}" for k, v in list(missing.items())[:10]]) if missing else "(none)"
    details = (
        f"Coverage={coverage_rate:.2%}, ReproSuccess={success_rate:.2%}, Status={status}\n"
        f"Missing tokens(top): {missing_top}\n\n"
        f"[coverage output]\n{(r1.stdout or '').strip()}\n\n"
        f"[repro output]\n{(r2.stdout or '').strip()}"
    )
    return status, details, str(cov_json), str(repro_json)


def run_ssvp_feature_status(data_dir: str, output_dir: str, split: str):
    root = Path(__file__).resolve().parents[1]
    py = sys.executable

    data_root = Path(data_dir) if (data_dir or "").strip() else Path(
        "D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips"
    )
    out_root = Path(output_dir) if (output_dir or "").strip() else Path("D:/capstone_data/ssvp_features_dm70_full_cpu")
    split_name = (split or "train").strip() or "train"

    verify_json = root / "artifacts" / "reports" / "ssvp_feature_verify.json"
    progress_json = root / "artifacts" / "reports" / "ssvp_feature_extract_progress.json"
    status_txt = root / "artifacts" / "reports" / "ssvp_feature_extraction_status.txt"

    verify_cmd = [
        py,
        str(root / "pipelines" / "verify_ssvp_features.py"),
        "--data-dir",
        str(data_root),
        "--output-dir",
        str(out_root),
        "--split",
        split_name,
        "--epoch",
        "0",
        "--output-json",
        str(verify_json),
    ]
    vr = subprocess.run(verify_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    verify = json.loads(verify_json.read_text(encoding="utf-8")) if verify_json.is_file() else {}
    progress = json.loads(progress_json.read_text(encoding="utf-8")) if progress_json.is_file() else {}
    status_text = status_txt.read_text(encoding="utf-8", errors="ignore") if status_txt.is_file() else "(status report missing)"

    ok = bool(verify.get("ok", False))
    coverage = float(verify.get("coverage_rate", 0.0))
    found = int(verify.get("found_count", 0))
    expected = int(verify.get("expected_count", 0))
    state = "PASS" if ok else "IN_PROGRESS/FAIL"

    extract_cmd_tpl = (
        "wsl -d Ubuntu -e env CUDA_VISIBLE_DEVICES= "
        "PYTHONPATH=/home/capstone/ssvp_slt/translation:/home/capstone/ssvp_slt/src "
        "/home/capstone/miniconda3/envs/ssvp_feat_cpu/bin/python "
        "/mnt/d/capstone/capstone/pipelines/run_ssvp_feature_extract_cpu.py "
        f"--data-dir /mnt/d/capstone_data/dailymoth/dailymoth-70h/blurred_clips "
        f"--output-dir /mnt/d/capstone_data/ssvp_features_dm70_full_cpu "
        f"--pretrained-model /mnt/d/capstone_data/third_party/ssvp_models/signhiera_mock.pth "
        f"--split {split_name} --progress-json /mnt/d/capstone/capstone/artifacts/reports/ssvp_feature_extract_progress_demo200.json "
        f"--num-items-per-shard 50 --start-shard 0 --end-shard -1 --continue-on-error"
    )

    details = (
        f"Verify={state}, Coverage={coverage:.2%}, Found={found}/{expected}\n"
        f"Progress shards done={len(progress.get('done_shards', []))}, failed={len(progress.get('failed_shards', []))}\n\n"
        f"[verify output]\n{(vr.stdout or '').strip()}\n\n"
        f"[status report]\n{status_text[:3000]}"
    )
    return state, details, str(verify_json), str(progress_json), extract_cmd_tpl


def _merge_transcripts(prev: str, new_text: str) -> str:
    prev = (prev or "").strip()
    new_text = (new_text or "").strip()
    if not new_text:
        return prev
    if not prev:
        return new_text

    prev_words = prev.split()
    new_words = new_text.split()
    max_k = min(len(prev_words), len(new_words))
    for k in range(max_k, 0, -1):
        if prev_words[-k:] == new_words[:k]:
            tail = new_words[k:]
            if not tail:
                return prev
            return (prev + " " + " ".join(tail)).strip()
    return (prev + " " + new_text).strip()


def _init_stream_state():
    return {
        "sr": None,
        "buffer": np.zeros(0, dtype=np.float32),
        "next_start_sample": 0,
    }


def transcribe_stream_handler(current_audio, state, transcript):
    """
    Streaming microphone ASR:
    - Build 3s window audio with 1s overlap (stride=2s)
    - Transcribe each window with Whisper
    - Merge incremental outputs to reduce duplication from overlaps
    """
    try:
        if state is None:
            state = _init_stream_state()
        if transcript is None:
            transcript = ""

        window_sec = 3.0
        overlap_sec = 1.0
        stride_sec = window_sec - overlap_sec  # 2.0

        # Gradio with Audio(type="numpy") streams tuples: (sample_rate, numpy_array)
        if isinstance(current_audio, tuple) and len(current_audio) == 2:
            sr = int(current_audio[0])
            audio_chunk = current_audio[1]
            chunk = np.asarray(audio_chunk)
        elif isinstance(current_audio, str):
            # Fallback: some configs stream a filepath.
            text = router.speech_to_text(current_audio)
            transcript = _merge_transcripts(transcript, text)
            return state, transcript
        else:
            return state, transcript

        if chunk.size == 0:
            return state, transcript

        # Convert to mono: Gradio usually gives shape [samples, channels].
        if chunk.ndim == 2:
            if chunk.shape[0] >= chunk.shape[1]:
                chunk = chunk.mean(axis=1)
            else:
                chunk = chunk.mean(axis=0)

        chunk = chunk.astype(np.float32, copy=False).flatten()
        # If input is PCM int-like range, normalize to [-1, 1] for Whisper.
        peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
        if peak > 1.5:
            chunk = chunk / max(peak, 1.0)

        # Reset buffer if sample rate changes mid-stream.
        if state["sr"] is None:
            state["sr"] = sr
        if state["sr"] != sr:
            state = _init_stream_state()
            state["sr"] = sr

        state["buffer"] = np.concatenate([state["buffer"], chunk])
        window_samples = int(window_sec * sr)
        stride_samples = int(stride_sec * sr)

        while len(state["buffer"]) >= state["next_start_sample"] + window_samples:
            start = state["next_start_sample"]
            end = start + window_samples
            window_audio = state["buffer"][start:end]

            text = speech_service.transcribe_audio(window_audio, sample_rate=sr)
            transcript = _merge_transcripts(transcript, text)

            state["next_start_sample"] += stride_samples

        # Trim consumed prefix to avoid unbounded memory growth.
        if state["next_start_sample"] > 0 and len(state["buffer"]) > window_samples:
            trim_at = state["next_start_sample"]
            state["buffer"] = state["buffer"][trim_at:]
            state["next_start_sample"] = 0

        return state, transcript
    except Exception as e:
        return state, (transcript or "") + f"\n[ASR error] {e}"


def transcribe_once_handler(current_audio, transcript):
    """
    Fallback for environments where stream callbacks are unstable:
    click once after recording and run one-shot ASR.
    """
    try:
        if transcript is None:
            transcript = ""
        if not current_audio:
            return transcript

        if isinstance(current_audio, tuple) and len(current_audio) == 2:
            sr = int(current_audio[0])
            chunk = np.asarray(current_audio[1])
            if chunk.ndim == 2:
                if chunk.shape[0] >= chunk.shape[1]:
                    chunk = chunk.mean(axis=1)
                else:
                    chunk = chunk.mean(axis=0)
            chunk = chunk.astype(np.float32, copy=False).flatten()
            peak = float(np.max(np.abs(chunk))) if chunk.size else 0.0
            if peak > 1.5:
                chunk = chunk / max(peak, 1.0)
            text = speech_service.transcribe_audio(chunk, sample_rate=sr)
        elif isinstance(current_audio, str):
            text = router.speech_to_text(current_audio)
        else:
            return transcript

        return _merge_transcripts(transcript, text)
    except Exception as e:
        return (transcript or "") + f"\n[ASR error] {e}"


with gr.Blocks(title="Capstone Multimodal Demo") as demo:
    gr.HTML(
        """
        <section class="hero-shell">
          <div class="hero-kicker">Capstone Demo Console</div>
          <h1>Speech, Gesture, and Retrieval in One Resource-Constrained System</h1>
          <p>
            The interface below brings together the trained WLASL30 gesture recognizer,
            Whisper speech transcription, TTS playback, and retrieval-based text-to-gesture rendering.
            It is designed for live demos, ablation comparison, and thesis screenshots rather than only raw debugging.
          </p>
          <div class="metric-strip">
            <div class="metric-pill"><span>Gesture to Text</span><strong>WLASL30 + rerank</strong></div>
            <div class="metric-pill"><span>Main Result</span><strong>70.59% test top-1</strong></div>
            <div class="metric-pill"><span>Speech to Text</span><strong>Whisper pipeline</strong></div>
            <div class="metric-pill"><span>Text to Gesture</span><strong>Retrieval baseline</strong></div>
          </div>
        </section>
        """
    )
    openai_env = gr.Textbox(
        label="API Status (loaded on startup)",
        value=_openai_env_status(),
        lines=3,
        interactive=False,
        elem_classes=["status-strip"],
    )
    with gr.Tabs() as app_tabs:
        with gr.Tab("Gesture -> Text/Speech"):
            g_default_samples = _gesture_sample_videos("wlasl_rule_rerank")
            g_default_path = g_default_samples[0] if g_default_samples else ""
            g_help = gr.Markdown(_gesture_backend_help("wlasl_rule_rerank"), elem_classes=["soft-card"])
            g_backend = gr.Dropdown(
                label="Gesture recognition backend",
                choices=_GESTURE_BACKENDS,
                value="wlasl_rule_rerank",
            )
            gr.Markdown(
                "This tab is the primary gesture-to-text demo surface. By default it uses the trained WLASL30 `wlasl_rule_rerank` pipeline, "
                "while SSVP and legacy backends remain available as baselines. Use the quick-pick samples for stable thesis screenshots, then switch to your own clips."
            )
            g_pick = gr.Dropdown(
                label=_gesture_picker_label("wlasl_rule_rerank"),
                choices=(g_default_samples if g_default_samples else ["(no local samples found)"]),
                value=(g_default_path if g_default_path else None),
                allow_custom_value=True,
            )
            g_path = gr.Textbox(
                label="Source clip path",
                placeholder="D:/capstone_data/wlasl/.../video.mp4",
                value=g_default_path,
            )
            g_in_prev = gr.Video(label="Source clip preview", height=240)
            with gr.Row():
                g_topk = gr.Slider(label="Candidate list size", minimum=1, maximum=5, step=1, value=5)
                g_tts = gr.Checkbox(label="Enable spoken output", value=False)
            g_btn = gr.Button("Run Gesture Demo")
            g_text = gr.Textbox(label="Recognition result")
            g_speech = gr.Textbox(label="Generated speech file")
            g_top = gr.Textbox(label="Candidate list")
            g_meta = gr.Textbox(label="Inference notes", lines=3)
            g_backend.change(
                _update_gesture_picker,
                inputs=[g_backend],
                outputs=[g_pick, g_path, g_in_prev, g_help],
            )
            g_pick.change(lambda p: p, inputs=[g_pick], outputs=[g_path])
            g_path.change(
                lambda p: p if (p and Path(p).is_file()) else None,
                inputs=[g_path],
                outputs=[g_in_prev],
            )
            g_btn.click(
                run_gesture_to_text,
                inputs=[g_path, g_tts, g_backend, g_topk],
                outputs=[g_text, g_speech, g_top, g_meta],
            )
    
            def _boot_g_preview():
                if g_default_path and Path(g_default_path).is_file():
                    return g_default_path
                return None
    
            demo.load(_boot_g_preview, outputs=[g_in_prev])
    
        with gr.Tab("Speech -> Text (Microphone Real-time)"):
            mic = gr.Audio(sources="microphone", type="numpy", label="Live microphone input (English)")
            stream_state = gr.State(value=_init_stream_state())
            transcript = gr.Textbox(label="Incremental transcript", lines=6)
    
            mic.stream(
                fn=transcribe_stream_handler,
                inputs=[mic, stream_state, transcript],
                outputs=[stream_state, transcript],
                time_limit=60,
                stream_every=1,
            )
    
            def clear_stream():
                return _init_stream_state(), ""
    
            oneshot_btn = gr.Button("Process Current Recording")
            oneshot_btn.click(
                fn=transcribe_once_handler,
                inputs=[mic, transcript],
                outputs=[transcript],
            )
    
            clear_btn = gr.Button("Reset Transcript")
            clear_btn.click(fn=clear_stream, inputs=[], outputs=[stream_state, transcript])
    
        with gr.Tab("Speech -> Text (File Path)"):
            s_path = gr.Textbox(label="Audio file path")
            s_btn = gr.Button("Transcribe File")
            s_text = gr.Textbox(label="Recognition result")
            s_btn.click(run_speech_to_text, inputs=[s_path], outputs=[s_text])
    
        with gr.Tab("Text -> Speech"):
            gr.Markdown(
                "Choose **OpenAI** for cloud synthesis or **Local** for pyttsx3. Output is written to a temporary WAV file. "
                "Long inputs are chunked and concatenated with ffmpeg when available. For defense demos, the most reliable setting is short text with streaming disabled. "
                "If OpenAI credentials are missing or the request times out, the app can fall back to the local engine."
            )
            ts_provider = gr.Radio(
                choices=["openai", "local"],
                value="openai",
                label="Speech synthesis backend",
            )
            ts_stream = gr.Checkbox(
                value=False,
                label="OpenAI streaming transport (usually keep off; ignored for local)",
            )
            ts_text = gr.Textbox(label="Text for synthesis", lines=4, placeholder="Type English text here...")
            with gr.Row():
                ts_btn = gr.Button("Generate Speech", variant="primary")
                ts_cancel = gr.Button("Cancel Synthesis")
            ts_audio = gr.Audio(label="Generated audio", type="filepath")
            ts_path = gr.Textbox(label="Output file path (hidden)", visible=False)
            ts_backend = gr.Textbox(label="Backend used", interactive=False)
            ts_evt = ts_btn.click(
                run_text_to_speech,
                inputs=[ts_text, ts_provider, ts_stream],
                outputs=[ts_audio, ts_path, ts_backend],
            )
            ts_cancel.click(fn=None, inputs=None, outputs=None, cancels=[ts_evt], queue=False)
    
        with gr.Tab("Text -> Gesture"):
            gr.Markdown(
                "This module is a retrieval-style visual response backend rather than a generative sign model. "
                "`retrieval_dm70` returns the closest single clip, `llm_multiretrieve_dm70` splits a sentence and stitches multiple clips, "
                "`text_to_pose_preview` shows a lightweight pose visualization, and `lexicon_video` uses a small lexicon-based video mapping. "
                "For live demos, start with `retrieval_dm70` because it is the fastest and most stable mode."
            )
            t2g_mode = gr.Dropdown(
                label="Gesture rendering backend",
                choices=[
                    "llm_multiretrieve_dm70",
                    "retrieval_dm70",
                    "text_to_pose_preview",
                    "lexicon_video",
                ],
                value="retrieval_dm70",
            )
            t_text = gr.Textbox(
                label="Input sentence",
                value="Floods hit Yellowstone. Roads were closed. Many tourists were affected.",
                lines=3,
            )
            with gr.Row():
                t_btn = gr.Button("Render Gesture Video", variant="primary")
                t_cancel = gr.Button("Cancel Render")
            t_video = gr.Video(label="Rendered video", height=320)
            t_match = gr.Textbox(label="Render notes", lines=8)
            t2g_evt = t_btn.click(
                run_text_to_gesture, inputs=[t_text, t2g_mode], outputs=[t_video, t_match]
            )
            t_cancel.click(
                fn=None,
                inputs=None,
                outputs=None,
                cancels=[t2g_evt],
                queue=False,
            )
    
        with gr.Tab("Gesture -> Text (Webcam / upload)"):
            gr.Markdown(
                "Upload or record a short clip, then run the same gesture pipeline used in the main demo tab. "
                "This view is designed for live input and quick fallback testing. For the trained result, keep "
                "`wlasl_rule_rerank` selected. Legacy and SSVP routes remain available for comparison."
            )
            w_vid = gr.Video(
                label="Live or uploaded clip",
                sources=["webcam", "upload"],
                format="mp4",
                height=260,
            )
            w_help = gr.Markdown(
                "For the trained pipeline, keep `wlasl_rule_rerank` selected. "
                "The first run may take longer while the cached classifiers warm up.",
                elem_classes=["soft-card"],
            )
            with gr.Row():
                w_backend = gr.Dropdown(
                    label="Gesture recognition backend",
                    choices=_GESTURE_BACKENDS,
                    value="wlasl_rule_rerank",
                )
                w_topk = gr.Slider(label="Candidate list size", minimum=1, maximum=5, step=1, value=5)
            with gr.Row():
                w_btn = gr.Button("Run Live Recognition", variant="primary")
                w_cancel = gr.Button("Cancel Recognition")
            w_text = gr.Textbox(label="Recognition result", lines=5)
            w_meta = gr.Textbox(label="Inference notes", lines=8)
            w_evt = w_btn.click(run_webcam_g2t, inputs=[w_vid, w_backend, w_topk], outputs=[w_text, w_meta])
            w_cancel.click(fn=None, inputs=None, outputs=None, cancels=[w_evt], queue=False)
    
        with gr.Tab("T2G Repro Dashboard"):
            rep_sent = gr.Textbox(
                label="Sentence list path",
                value="D:/capstone/capstone/configs/repro_sentences.txt",
            )
            rep_lex = gr.Textbox(
                label="Lexicon file path",
                value="D:/capstone/capstone/configs/t2g_lexicon.sample.json",
            )
            rep_btn = gr.Button("Run Dashboard Checks")
            rep_status = gr.Textbox(label="Dashboard summary")
            rep_detail = gr.Textbox(label="Dashboard details", lines=12)
            rep_cov = gr.Textbox(label="Coverage report path")
            rep_repro = gr.Textbox(label="Reproduction report path")
            rep_btn.click(
                run_t2g_reports,
                inputs=[rep_sent, rep_lex],
                outputs=[rep_status, rep_detail, rep_cov, rep_repro],
            )
    
        with gr.Tab("SSVP Feature Dashboard"):
            ssvp_data = gr.Textbox(
                label="SSVP dataset root",
                value="D:/capstone_data/dailymoth/dailymoth-70h/blurred_clips",
            )
            ssvp_out = gr.Textbox(
                label="SSVP feature cache root",
                value="D:/capstone_data/ssvp_features_dm70_full_cpu",
            )
            ssvp_split = gr.Dropdown(
                choices=["train", "val", "test"],
                value="train",
                label="Dataset split",
            )
            ssvp_btn = gr.Button("Refresh Dashboard")
            ssvp_state = gr.Textbox(label="Status summary")
            ssvp_detail = gr.Textbox(label="Status details", lines=14)
            ssvp_verify = gr.Textbox(label="Verification report path")
            ssvp_progress = gr.Textbox(label="Progress report path")
            ssvp_cmd = gr.Textbox(label="Extraction command template", lines=4)
            ssvp_btn.click(
                run_ssvp_feature_status,
                inputs=[ssvp_data, ssvp_out, ssvp_split],
                outputs=[ssvp_state, ssvp_detail, ssvp_verify, ssvp_progress, ssvp_cmd],
            )

    demo.load(_openai_env_status, outputs=[openai_env])

    app_tabs.select(
        fn=None,
        inputs=None,
        outputs=None,
        cancels=[t2g_evt, ts_evt, w_evt],
        queue=False,
    )


def _gradio_allowed_paths() -> list[str]:
    """Gradio only serves Video/Audio from cwd, temp, or explicit allowed dirs (security)."""
    root = Path(__file__).resolve().parents[1]
    out: list[str] = [str(root.resolve()), str((root / "artifacts").resolve())]
    rc = load_config("runtime_config")
    for key in ("data_root",):
        raw = rc.get(key)
        if raw:
            p = Path(str(raw))
            if p.is_dir():
                out.append(str(p.resolve()))
    cap = Path("D:/capstone_data")
    if cap.is_dir():
        s = str(cap.resolve())
        if s not in out:
            out.append(s)
    tmp = Path(tempfile.gettempdir()).resolve()
    if str(tmp) not in out:
        out.append(str(tmp))
    return out


def _pick_listen_port(host: str, preferred: int, max_tries: int = 40) -> tuple[int, bool]:
    """Return (port, used_fallback). Try `preferred`, then increment if busy."""
    bind_host = "127.0.0.1" if host in ("127.0.0.1", "0.0.0.0") else host
    for p in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((bind_host, p))
                return p, p != preferred
            except OSError:
                continue
    return preferred, False


if __name__ == "__main__":
    rt = load_config("runtime_config")
    host = str(rt.get("gradio_host", "127.0.0.1"))
    preferred = int(os.environ.get("GRADIO_SERVER_PORT", rt.get("gradio_port", 7860)))
    port, bumped = _pick_listen_port(host, preferred)
    if bumped:
        print(f"[gradio] Port {preferred} was busy; using {port} instead.")
    demo.queue()
    demo.launch(
        server_name=host,
        server_port=port,
        css=_APP_CSS,
        allowed_paths=_gradio_allowed_paths(),
        show_error=True,
    )
