#!/usr/bin/env python3
"""Standalone Live Camera Conversational Voice Assistant powered by Gemini.

Opens your laptop webcam, lets you cue a voice question with the SPACE bar
(press SPACE to start recording, press SPACE again to send), captures the
current video frame + your voice audio, and speaks Gemini's answer aloud.

Usage:
    export GEMINI_API_KEY="your-api-key"
    python3 tools/live_camera_assistant.py

Options:
    --camera 0          Webcam index (default: 0)
    --mic-index 0       Microphone index for ffmpeg avfoundation / sounddevice / pyaudio
    --model gemini-2.5-flash
    --no-tts            Print answers only without speaking them aloud
    --max-seconds 15    Safety cap per voice recording
"""

from __future__ import annotations

import argparse
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False

try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError:
    HAS_PYTTSX3 = False


SYSTEM_INSTRUCTION = (
    "You are a helpful, concise real-time visual AI assistant. "
    "The user is showing you a live view from their camera and asking a question "
    "(either via spoken audio or text). "
    "Answer directly in 1-3 clear, natural sentences suitable for text-to-speech. "
    "Describe only what is actually visible in the current camera frame (and recent conversation context). "
    "If something is unclear or out of frame, say so briefly."
)


class AudioRecorder:
    """Cross-platform push-to-talk audio recorder (sounddevice -> pyaudio -> ffmpeg)."""

    def __init__(self, sample_rate: int = 16000, mic_index: int = 0):
        self.sample_rate = sample_rate
        self.mic_index = mic_index
        self.is_recording = False
        self._backend = self._detect_backend()
        self._frames: List[np.ndarray] = []
        self._sd_stream: Any = None
        self._pa_instance: Any = None
        self._pa_stream: Any = None
        self._pa_chunks: List[bytes] = []
        self._ffmpeg_proc: Optional[subprocess.Popen[bytes]] = None
        self._ffmpeg_wav_path: Optional[Path] = None

    @staticmethod
    def _detect_backend() -> str:
        if HAS_SOUNDDEVICE:
            return "sounddevice"
        if HAS_PYAUDIO:
            return "pyaudio"
        if shutil.which("ffmpeg"):
            return "ffmpeg"
        raise RuntimeError(
            "No audio recording backend found. Install `sounddevice` or `pyaudio`, "
            "or ensure `ffmpeg` is on PATH."
        )

    @property
    def backend_name(self) -> str:
        return self._backend

    def start(self) -> None:
        if self.is_recording:
            return
        self.is_recording = True

        if self._backend == "sounddevice":
            self._frames = []

            def _cb(indata, frames, time_info, status):
                if self.is_recording:
                    self._frames.append(indata.copy())

            self._sd_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                device=self.mic_index if self.mic_index >= 0 else None,
                callback=_cb,
            )
            self._sd_stream.start()

        elif self._backend == "pyaudio":
            self._pa_chunks = []
            self._pa_instance = pyaudio.PyAudio()

            def _pa_cb(in_data, frame_count, time_info, status):
                if self.is_recording:
                    self._pa_chunks.append(in_data)
                return (None, pyaudio.paContinue)

            self._pa_stream = self._pa_instance.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.mic_index,
                frames_per_buffer=1024,
                stream_callback=_pa_cb,
            )
            self._pa_stream.start_stream()

        elif self._backend == "ffmpeg":
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            self._ffmpeg_wav_path = Path(tmp.name)

            sys_name = platform.system()
            if sys_name == "Darwin":
                input_args = ["-f", "avfoundation", "-i", f":{self.mic_index}"]
            elif sys_name == "Linux":
                input_args = ["-f", "pulse", "-i", "default"]
            else:
                input_args = ["-f", "dshow", "-i", "audio=default"]

            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                *input_args,
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "-sample_fmt",
                "s16",
                str(self._ffmpeg_wav_path),
            ]
            self._ffmpeg_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def stop_and_get_wav_bytes(self) -> bytes:
        if not self.is_recording:
            return b""
        self.is_recording = False

        if self._backend == "sounddevice":
            if self._sd_stream is not None:
                self._sd_stream.stop()
                self._sd_stream.close()
                self._sd_stream = None
            if not self._frames:
                return b""
            pcm = np.concatenate(self._frames, axis=0).tobytes()
            return self._pcm_to_wav_bytes(pcm)

        if self._backend == "pyaudio":
            if self._pa_stream is not None:
                self._pa_stream.stop_stream()
                self._pa_stream.close()
                self._pa_stream = None
            if self._pa_instance is not None:
                self._pa_instance.terminate()
                self._pa_instance = None
            if not self._pa_chunks:
                return b""
            return self._pcm_to_wav_bytes(b"".join(self._pa_chunks))

        if self._backend == "ffmpeg" and self._ffmpeg_proc is not None:
            proc = self._ffmpeg_proc
            self._ffmpeg_proc = None
            try:
                if proc.stdin:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
                proc.wait(timeout=3)
            except Exception:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()

            wav_path = self._ffmpeg_wav_path
            self._ffmpeg_wav_path = None
            if wav_path and wav_path.exists():
                data = wav_path.read_bytes()
                wav_path.unlink(missing_ok=True)
                return data
            return b""

        return b""

    def _pcm_to_wav_bytes(self, pcm_bytes: bytes) -> bytes:
        import io

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()


class Speaker:
    """Non-blocking text-to-speech helper (macOS `say` or `pyttsx3`)."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._lock = threading.Lock()
        self._current_proc: Optional[subprocess.Popen[bytes]] = None

    def speak_async(self, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        threading.Thread(target=self._speak_blocking, args=(text,), daemon=True).start()

    def _speak_blocking(self, text: str) -> None:
        with self._lock:
            if platform.system() == "Darwin" and shutil.which("say"):
                if self._current_proc and self._current_proc.poll() is None:
                    self._current_proc.terminate()
                self._current_proc = subprocess.Popen(["say", text])
                self._current_proc.wait()
            elif HAS_PYTTSX3:
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()


class LiveCameraAssistant:
    """Maintains Gemini multimodal conversation over live camera frames."""

    DEFAULT_FALLBACK_MODELS = [
        "gemini-flash-latest",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
    ]

    def __init__(self, api_key: str, model_name: str = "gemini-flash-lite-latest", timeout_ms: int = 25000):
        if not HAS_GENAI:
            raise RuntimeError("google-genai is not installed. Run: pip install google-genai")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self.model_name = model_name
        self.history: List[Dict[str, str]] = []

    def clear_history(self) -> None:
        self.history.clear()

    def _discover_flash_models(self) -> List[str]:
        """Query the API for available Gemini Flash models as a last-resort fallback."""
        discovered: List[str] = []
        try:
            for m in self.client.models.list():
                name = getattr(m, "name", "") or ""
                short = name.replace("models/", "")
                if "flash" in short and "tts" not in short and "image" not in short:
                    discovered.append(short)
        except Exception:
            pass
        return discovered

    def _generate_with_fallback(self, contents: List[Any]) -> Any:
        """Call generate_content with short retry on 503/429 and automatic model fallback."""
        candidates: List[str] = [self.model_name]
        for fb in self.DEFAULT_FALLBACK_MODELS:
            if fb not in candidates:
                candidates.append(fb)

        last_exc: Optional[Exception] = None
        tried: set[str] = set()
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.3,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

        i = 0
        while i < len(candidates):
            model = candidates[i]
            i += 1
            if model in tried:
                continue
            tried.add(model)

            # Quick retry once if primary model has a transient 503/429
            attempts = 2 if model == self.model_name else 1
            for attempt in range(attempts):
                try:
                    resp = self.client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    )
                    self.model_name = model  # Stick with the working model for subsequent turns
                    return resp
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc)
                    is_transient = any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                    is_missing = "404" in msg or "NOT_FOUND" in msg
                    if is_transient and attempt + 1 < attempts:
                        time.sleep(1.0)
                        continue
                    if is_transient or is_missing:
                        # Dynamically append any live flash models if we haven't yet
                        if i >= len(candidates):
                            for extra in self._discover_flash_models():
                                if extra not in tried:
                                    candidates.append(extra)
                        if i < len(candidates):
                            print(f"[!] {model} unavailable ({'503/busy' if is_transient else '404'}), falling back to {candidates[i]}...")
                        break
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini models available.")

    def ask_with_frame(
        self,
        frame_bgr: np.ndarray,
        audio_wav_bytes: Optional[bytes] = None,
        text_question: Optional[str] = None,
    ) -> str:
        ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Failed to encode camera frame as JPEG.")

        contents: List[Any] = [
            types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")
        ]

        history_block = ""
        if self.history:
            recent = self.history[-8:]
            history_block = "Recent conversation:\n" + "\n".join(
                f"{t['role'].capitalize()}: {t['text']}" for t in recent
            ) + "\n\n"

        if audio_wav_bytes:
            contents.append(types.Part.from_bytes(data=audio_wav_bytes, mime_type="audio/wav"))
            contents.append(
                f"{history_block}Listen to the user's spoken question in the audio clip and answer it "
                f"based on the live camera image. If the audio is silent or unintelligible, say so briefly."
            )
            turn_label = "[Voice question]"
        elif text_question:
            contents.append(f"{history_block}User question: {text_question.strip()}")
            turn_label = text_question.strip()
        else:
            return "Please ask a question."

        response = self._generate_with_fallback(contents)
        answer = (response.text or "").strip() or "I couldn't generate an answer."
        self.history.append({"role": "user", "text": turn_label})
        self.history.append({"role": "assistant", "text": answer})
        return answer


def draw_hud(
    frame: np.ndarray,
    status_text: str,
    status_color: tuple[int, int, int],
    last_answer: str,
) -> np.ndarray:
    """Draw a clean status banner and latest answer onto the preview frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Top status bar
    cv2.rectangle(vis, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.putText(vis, status_text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    # Bottom answer bar
    if last_answer:
        cv2.rectangle(vis, (0, h - 54), (w, h), (20, 20, 20), -1)
        snippet = last_answer if len(last_answer) <= 85 else last_answer[:82] + "..."
        cv2.putText(vis, snippet, (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)

    return vis


def list_devices() -> None:
    """Print available cameras and microphones to help pick --camera and --mic-index."""
    print("\n=== OpenCV Camera Indices (use with --camera N) ===")
    try:
        cv2.setLogLevel(0)
    except Exception:
        pass
    found_any = False
    for idx in range(6):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  [{idx}] OpenCV camera available ({w}x{h})")
            found_any = True
            cap.release()
    if not found_any:
        print("  (No OpenCV cameras opened in indices 0..5)")

    if platform.system() == "Darwin" and shutil.which("ffmpeg"):
        print("\n=== macOS AVFoundation Devices (names & mic indices) ===")
        proc = subprocess.run(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
        )
        for line in proc.stderr.splitlines():
            if "AVFoundation" in line and ("] [" in line or "devices:" in line):
                print(" ", line.split("] ", 1)[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Camera Voice Assistant with Gemini")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--mic-index", type=int, default=0, help="Microphone device index (default: 0)")
    parser.add_argument("--list-devices", action="store_true", help="List available cameras and mics and exit")
    parser.add_argument("--list-models", action="store_true", help="List available Gemini models for your API key and exit")
    parser.add_argument("--api-key", default=None, help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--model", default="gemini-flash-lite-latest", help="Gemini model name")
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken audio output")
    parser.add_argument("--max-seconds", type=float, default=15.0, help="Max recording length per question")
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    api_key = args.api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[!] GEMINI_API_KEY is not set. Pass --api-key YOUR_KEY or export GEMINI_API_KEY.")
        sys.exit(1)

    if args.list_models:
        client = genai.Client(api_key=api_key)
        print("\n=== Available Gemini Models ===")
        for m in client.models.list():
            print(" ", getattr(m, "name", m))
        return

    assistant = LiveCameraAssistant(api_key=api_key, model_name=args.model)
    recorder = AudioRecorder(mic_index=args.mic_index)
    speaker = Speaker(enabled=not args.no_tts)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    print("\n" + "=" * 62)
    print("  LIVE CAMERA CONVERSATIONAL ASSISTANT (Gemini)")
    print("=" * 62)
    print(f"  Model          : {args.model}")
    print(f"  Audio Backend  : {recorder.backend_name}")
    print("  Controls (focus the video window):")
    print("    SPACE  -> Start / Stop voice question")
    print("    T      -> Type a question in terminal")
    print("    C      -> Clear conversation history")
    print("    Q/ESC  -> Quit")
    print("=" * 62 + "\n")

    result_queue: queue.Queue[tuple[str, str]] = queue.Queue()
    is_thinking = False
    think_start_time = 0.0
    rec_start_time = 0.0
    last_answer = ""

    def run_query(frame_snapshot: np.ndarray, wav_bytes: Optional[bytes], text_q: Optional[str]) -> None:
        t0 = time.monotonic()
        try:
            ans = assistant.ask_with_frame(frame_snapshot, audio_wav_bytes=wav_bytes, text_question=text_q)
            elapsed = time.monotonic() - t0
            result_queue.put(("ok", f"{elapsed:.1f}s|{ans}"))
        except Exception as exc:
            elapsed = time.monotonic() - t0
            result_queue.put(("err", f"Gemini error after {elapsed:.1f}s: {exc}"))

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Poll background Gemini responses
            try:
                kind, msg = result_queue.get_nowait()
                is_thinking = False
                if kind == "ok":
                    elapsed_str, ans_text = msg.split("|", 1)
                    last_answer = ans_text
                    print(f"\nAssistant ({elapsed_str}): {ans_text}\n")
                    speaker.speak_async(ans_text)
                else:
                    last_answer = msg
                    print(f"\n[!] {msg}\n")
            except queue.Empty:
                pass

            # Auto-stop recording if max_seconds exceeded
            if recorder.is_recording and (time.monotonic() - rec_start_time) >= args.max_seconds:
                wav_bytes = recorder.stop_and_get_wav_bytes()
                if wav_bytes:
                    is_thinking = True
                    threading.Thread(
                        target=run_query,
                        args=(frame.copy(), wav_bytes, None),
                        daemon=True,
                    ).start()

            if recorder.is_recording:
                elapsed = time.monotonic() - rec_start_time
                status = f"REC {elapsed:.1f}s - Press SPACE to send"
                color = (60, 60, 255)
            elif is_thinking:
                elapsed = time.monotonic() - think_start_time
                status = f"Thinking... {elapsed:.1f}s"
                color = (0, 215, 255)
            else:
                status = "SPACE: Voice | T: Type | C: Clear | Q: Quit"
                color = (80, 230, 120)

            cv2.imshow("Live Camera Assistant", draw_hud(frame, status, color, last_answer))
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("c"):
                assistant.clear_history()
                last_answer = "Conversation cleared."
                print("[i] Conversation history cleared.")
            elif key == ord(" ") and not is_thinking:
                if not recorder.is_recording:
                    recorder.start()
                    rec_start_time = time.monotonic()
                    print("[*] Recording voice question... press SPACE again to send.")
                else:
                    wav_bytes = recorder.stop_and_get_wav_bytes()
                    if len(wav_bytes) < 1000:
                        print("[!] Recording too short/empty; try again.")
                    else:
                        is_thinking = True
                        think_start_time = time.monotonic()
                        print(f"[+] Sending frame + voice ({len(wav_bytes) // 1024} KB) to {args.model}...")
                        threading.Thread(
                            target=run_query,
                            args=(frame.copy(), wav_bytes, None),
                            daemon=True,
                        ).start()
            elif key == ord("t") and not is_thinking and not recorder.is_recording:
                user_q = input("\nType your question: ").strip()
                if user_q:
                    is_thinking = True
                    think_start_time = time.monotonic()
                    print(f"[+] Sending frame + text to {args.model}...")
                    threading.Thread(
                        target=run_query,
                        args=(frame.copy(), None, user_q),
                        daemon=True,
                    ).start()
    finally:
        if recorder.is_recording:
            recorder.stop_and_get_wav_bytes()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
