"""Pluggable transcription backends. Add a class + register it in BACKENDS."""
import subprocess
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


class FasterWhisperTranscriber:
    def __init__(self, model: str, device: str, compute_type: str, language: str | None):
        self.model_name, self.device, self.compute_type, self.language = model, device, compute_type, language
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # lazy: heavy import / model download
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, path: str) -> TranscriptionResult:
        segs, info = self._load().transcribe(decode_audio(path), language=self.language, vad_filter=True)
        segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segs]
        return TranscriptionResult(
            text=" ".join(s["text"] for s in segments).strip(),
            language=info.language, language_probability=info.language_probability,
            duration=info.duration, model=f"faster-whisper:{self.model_name}", segments=segments)


class DummyTranscriber:
    """For tests / dry runs: WHISPER_BACKEND=dummy."""
    def __init__(self, model="dummy", **_):
        self.model_name = model

    def transcribe(self, path: str) -> TranscriptionResult:
        return TranscriptionResult("dummy transcript", "en", 1.0, 0.0, f"dummy:{self.model_name}", [])


def build_transcriber(settings):
    if settings.whisper_backend == "faster-whisper":
        return FasterWhisperTranscriber(settings.whisper_model, settings.whisper_device,
                                        settings.whisper_compute_type, settings.whisper_language)
    if settings.whisper_backend == "dummy":
        return DummyTranscriber(settings.whisper_model)
    raise ValueError(f"Unknown WHISPER_BACKEND {settings.whisper_backend!r}")
