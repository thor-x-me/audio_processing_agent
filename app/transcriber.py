"""Pluggable transcription backends. Add a class + register it in BACKENDS."""
import subprocess
import threading
from dataclasses import dataclass, field


@dataclass
class TranscriptionResult:
    text: str
    language: str | None
    language_probability: float | None
    duration: float | None
    model: str
    segments: list[dict] = field(default_factory=list)


def decode_audio(path: str):
    """Decode any audio file to 16 kHz mono float32 via ffmpeg (must be installed)."""
    import numpy as np
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le",
                        "-ac", "1", "-ar", "16000", "-"], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode audio: {p.stderr.decode()[-300:]}")
    return np.frombuffer(p.stdout, dtype=np.float32)


def resolve_device(device: str, compute_type: str) -> list[tuple[str, str]]:
    """Ordered (device, compute_type) attempts. 'auto' = Apple GPU (mps) on Apple Silicon, else CPU.
    CTranslate2 'auto' only looks for CUDA, so it silently picked slow CPU/float32 on Macs."""
    import platform
    if device == "auto":
        cpu = ("cpu", "int8" if compute_type == "default" else compute_type)
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            return [("mps", "float16" if compute_type == "default" else compute_type), cpu]
        return [("auto", compute_type)]
    return [(device, compute_type)]


class FasterWhisperTranscriber:
    def __init__(self, model: str, device: str, compute_type: str, language: str | None):
        self.model_name, self.device, self.compute_type, self.language = model, device, compute_type, language
        self._model, self.active = None, "?"

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # lazy: heavy import / model download
            err = None
            for dev, ctype in resolve_device(self.device, self.compute_type):
                try:
                    self._model = WhisperModel(self.model_name, device=dev, compute_type=ctype)
                    self.active = f"{dev}/{ctype}"
                    break
                except Exception as e:  # noqa: BLE001  fall through to the next option (e.g. CPU)
                    err = e
            if self._model is None:
                raise err
        return self._model

    def transcribe(self, path: str, on_progress=None) -> TranscriptionResult:
        segs, info = self._load().transcribe(decode_audio(path), language=self.language, vad_filter=True)
        segments = []
        for s in segs:  # lazy generator: decoding happens here, so report progress per segment
            segments.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
            if on_progress and info.duration:
                on_progress(min(s.end / info.duration, 1.0), info.duration)
        return TranscriptionResult(
            text=" ".join(s["text"] for s in segments).strip(),
            language=info.language, language_probability=info.language_probability,
            duration=info.duration, model=f"faster-whisper:{self.model_name}@{self.active}", segments=segments)


class DummyTranscriber:
    """For tests / dry runs: WHISPER_BACKEND=dummy."""
    def __init__(self, model="dummy", **_):
        self.model_name = model

    def transcribe(self, path: str, on_progress=None) -> TranscriptionResult:
        if on_progress:
            on_progress(0.5, 0.0)
        return TranscriptionResult("dummy transcript", "en", 1.0, 0.0, f"dummy:{self.model_name}", [])


MODEL_CHOICES = ["tiny", "base", "small", "medium", "large-v3", "distil-large-v3"]


class TranscriberPool:
    """Hands out a transcriber per model name; keeps only one model loaded to save RAM."""
    def __init__(self, settings):
        self.s, self._cache, self._lock = settings, {}, threading.Lock()

    def evict(self, model: str):
        with self._lock:
            self._cache.pop(model, None)

    def get(self, model: str):
        with self._lock:
            if model not in self._cache:
                self._cache.clear()
                if self.s.whisper_backend == "faster-whisper":
                    self._cache[model] = FasterWhisperTranscriber(
                        model, self.s.whisper_device, self.s.whisper_compute_type, self.s.whisper_language)
                elif self.s.whisper_backend == "dummy":
                    self._cache[model] = DummyTranscriber(model)
                else:
                    raise ValueError(f"Unknown WHISPER_BACKEND {self.s.whisper_backend!r}")
            return self._cache[model]
