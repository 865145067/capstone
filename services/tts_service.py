from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

# OpenAI TTS (Text -> Speech) environment:
#   OPENAI_API_KEY      — required for provider openai
#   OPENAI_BASE_URL     — optional; OpenAI-compatible API root (e.g. third-party proxy). Omit for api.openai.com
#   OPENAI_API_BASE     — alias for OPENAI_BASE_URL
#   OPENAI_TTS_MODEL    — default tts-1 (lower latency); use gpt-4o-mini-tts for newer/voice-style model
#   OPENAI_TTS_VOICE    — default alloy
#   OPENAI_TTS_FORMAT   — default wav
#   OPENAI_TIMEOUT      — HTTP timeout seconds for OpenAI calls (default 240)
#   OPENAI_TTS_MAX_CHUNK — max characters per API call (default 3500); longer text is split + ffmpeg concat
#   TTS_LOCAL_MAX_CHUNK  — max characters per pyttsx3 chunk (default 800); long local text is split + ffmpeg concat
#   OPENAI_TTS_FORCE_NO_STREAM — if 1/true, never use streaming HTTP for OpenAI TTS (avoids hangs on some networks)
#   TTS_PROVIDER        — openai | (fallback) local pyttsx3


class TTSService:
    def __init__(self) -> None:
        self._engine = None
        self._last_backend = "unknown"
        self._last_info = ""

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            import pyttsx3
        except ImportError as exc:
            raise RuntimeError("pyttsx3 is not installed. Run: pip install pyttsx3") from exc
        self._engine = pyttsx3.init()
        return self._engine

    @staticmethod
    def _safe_stem(text: str, max_len: int = 40) -> str:
        raw = (text or "speech").strip().lower()
        raw = re.sub(r"[^a-z0-9]+", "_", raw)
        raw = raw.strip("_") or "speech"
        return raw[:max_len]

    @staticmethod
    def _make_openai_client():
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is not installed. Run: pip install openai") from exc

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        base = (
            os.environ.get("OPENAI_BASE_URL", "").strip()
            or os.environ.get("OPENAI_API_BASE", "").strip()
        )
        kwargs: dict = {"api_key": api_key}
        if base:
            kwargs["base_url"] = base.rstrip("/")
        try:
            timeout = float(os.environ.get("OPENAI_TIMEOUT", "240").strip() or "240")
        except ValueError:
            timeout = 240.0
        try:
            import httpx

            kwargs["timeout"] = httpx.Timeout(timeout, connect=min(30.0, timeout))
        except Exception:
            kwargs["timeout"] = timeout
        return OpenAI(**kwargs), base

    @staticmethod
    def _split_tts_chunks(text: str, max_len: int) -> list[str]:
        """Split long text for TTS API (character limit per request)."""
        text = (text or "").strip()
        if len(text) <= max_len:
            return [text]
        out: list[str] = []
        rest = text
        while rest:
            if len(rest) <= max_len:
                out.append(rest)
                break
            cut = rest.rfind(" ", 0, max_len)
            if cut < max_len // 2:
                cut = max_len
            piece = rest[:cut].strip()
            rest = rest[cut:].strip()
            if piece:
                out.append(piece)
        return [x for x in out if x]

    @staticmethod
    def _ffmpeg_concat_audio(paths: list[Path], out_path: Path) -> None:
        import shutil

        if len(paths) == 1:
            shutil.copyfile(paths[0], out_path)
            return
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            list_path = Path(f.name)
            for p in paths:
                ap = p.resolve().as_posix().replace("'", "'\\''")
                f.write(f"file '{ap}'\n")
        try:
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_path),
                    "-c",
                    "copy",
                    str(out_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if r.returncode != 0 or not out_path.is_file():
                raise RuntimeError(r.stdout[-1500:] if r.stdout else "ffmpeg concat failed")
        finally:
            list_path.unlink(missing_ok=True)

    def _synthesize_local_pyttsx3(self, text: str, out_path: Path) -> None:
        """Chunk long text so pyttsx3 does not block for many minutes on huge strings."""
        try:
            max_chunk = int(os.environ.get("TTS_LOCAL_MAX_CHUNK", "800").strip() or "800")
        except ValueError:
            max_chunk = 800
        max_chunk = max(200, min(max_chunk, 4000))
        chunks = self._split_tts_chunks(text, max_chunk)
        engine = self._get_engine()
        if len(chunks) == 1:
            engine.save_to_file(chunks[0], str(out_path))
            engine.runAndWait()
            if not out_path.is_file():
                raise RuntimeError("Local TTS output was not created.")
            return
        tmp_dir = Path(tempfile.mkdtemp(prefix="capstone_tts_local_"))
        part_paths: list[Path] = []
        try:
            for i, ch in enumerate(chunks):
                part = tmp_dir / f"part_{i:04d}.wav"
                engine.save_to_file(ch, str(part))
                engine.runAndWait()
                part_paths.append(part)
            self._ffmpeg_concat_audio(part_paths, out_path)
        finally:
            for p in part_paths:
                p.unlink(missing_ok=True)
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
        if not out_path.is_file():
            raise RuntimeError("Local TTS output was not created.")

    def _synthesize_openai_one(
        self,
        client: object,
        text: str,
        out_path: Path,
        model: str,
        voice: str,
        audio_format: str,
        *,
        use_streaming_http: bool,
    ) -> None:
        force_no_stream = os.environ.get("OPENAI_TTS_FORCE_NO_STREAM", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        use_stream = not force_no_stream and (
            use_streaming_http or os.environ.get("OPENAI_TTS_STREAM", "0").strip().lower() in ("1", "true", "yes")
        )
        if use_stream:
            with client.audio.speech.with_streaming_response.create(
                model=model,
                voice=voice,
                input=text,
                response_format=audio_format,
            ) as response:
                response.stream_to_file(out_path)
        else:
            response = client.audio.speech.create(
                model=model,
                voice=voice,
                input=text,
                response_format=audio_format,
            )
            content = getattr(response, "content", None)
            if content is None:
                raise RuntimeError("OpenAI TTS returned empty body.")
            out_path.write_bytes(content)

    def _synthesize_openai(self, text: str, out_path: Path, *, use_streaming_http: bool) -> str:
        client, base = self._make_openai_client()

        model = os.environ.get("OPENAI_TTS_MODEL", "tts-1").strip() or "tts-1"
        voice = os.environ.get("OPENAI_TTS_VOICE", "alloy").strip() or "alloy"
        audio_format = os.environ.get("OPENAI_TTS_FORMAT", "wav").strip() or "wav"
        host = urlparse(base).netloc if base else "api.openai.com"
        try:
            max_chunk = int(os.environ.get("OPENAI_TTS_MAX_CHUNK", "3500").strip() or "3500")
        except ValueError:
            max_chunk = 3500
        max_chunk = max(500, min(max_chunk, 4000))

        chunks = self._split_tts_chunks(text, max_chunk)
        stream_note = "streaming_http" if use_streaming_http else "buffered"
        self._last_info = f"OpenAI TTS @ {host}, chunks={len(chunks)}, mode={stream_note}"

        if len(chunks) == 1:
            self._synthesize_openai_one(
                client, chunks[0], out_path, model, voice, audio_format, use_streaming_http=use_streaming_http
            )
            return str(out_path)

        tmp_dir = out_path.parent / "_tts_parts"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        part_paths: list[Path] = []
        try:
            for i, ch in enumerate(chunks):
                part = tmp_dir / f"part_{i:04d}.wav"
                self._synthesize_openai_one(
                    client, ch, part, model, voice, audio_format, use_streaming_http=use_streaming_http
                )
                part_paths.append(part)
            self._ffmpeg_concat_audio(part_paths, out_path)
        finally:
            for p in part_paths:
                p.unlink(missing_ok=True)
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
        return str(out_path)

    def synthesize(
        self,
        text: str,
        *,
        provider: str | None = None,
        use_streaming_http: bool = False,
    ) -> str:
        msg = (text or "").strip()
        if not msg:
            raise ValueError("Text is empty.")

        fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix=f"{self._safe_stem(msg)}_tts_")
        os.close(fd)
        out_path = Path(tmp_name)
        provider = (provider or os.environ.get("TTS_PROVIDER", "openai") or "openai").strip().lower()

        if provider == "openai":
            try:
                out = self._synthesize_openai(msg, out_path, use_streaming_http=use_streaming_http)
                self._last_backend = "openai"
                return out
            except Exception as e:
                if use_streaming_http:
                    try:
                        print(f"[TTS] OpenAI streaming failed ({e}), retrying without streaming HTTP...")
                        out = self._synthesize_openai(msg, out_path, use_streaming_http=False)
                        self._last_backend = "openai"
                        self._last_info = (self._last_info or "") + " (non-streaming retry OK)"
                        return out
                    except Exception as e2:
                        e = e2
                # Fall back to local engine for demo continuity.
                fallback = os.environ.get("TTS_FALLBACK_LOCAL", "1").strip() not in {"0", "false", "False"}
                if not fallback:
                    raise
                self._last_info = f"fallback from openai: {e}"
                print(f"[TTS] OpenAI failed, fallback to local engine: {e}")

        self._synthesize_local_pyttsx3(msg, out_path)
        self._last_backend = "local(pyttsx3)"
        if not self._last_info:
            self._last_info = "Local system speech engine (chunked if long)"
        return str(out_path)

    def get_last_backend(self) -> str:
        info = (self._last_info or "").strip()
        if info:
            return f"{self._last_backend} [{info}]"
        return self._last_backend
