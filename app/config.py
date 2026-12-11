import os
from dataclasses import dataclass
from pathlib import Path

RETENTION_CHOICES = {"24h": 24 * 3600, "7d": 7 * 86400, "30d": 30 * 86400, "never": None}


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


@dataclass
class Settings:
    data_dir: Path
    max_upload_bytes: int
    whisper_backend: str
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_language: str | None
    default_retention: str
    worker_count: int
    admin_token: str
    trust_proxy: bool

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        e = os.environ.get
        retention = e("AUDIO_RETENTION", "24h").strip().lower()
        if retention not in RETENTION_CHOICES:
            raise ValueError(f"AUDIO_RETENTION must be one of {list(RETENTION_CHOICES)}")
        return cls(
            data_dir=Path(e("DATA_DIR", "./data")).resolve(),
            max_upload_bytes=int(float(e("MAX_UPLOAD_MB", "100")) * 1024 * 1024),
            whisper_backend=e("WHISPER_BACKEND", "faster-whisper"),
            whisper_model=e("WHISPER_MODEL", "base"),
            whisper_device=e("WHISPER_DEVICE", "auto"),
            whisper_compute_type=e("WHISPER_COMPUTE_TYPE", "default"),
            whisper_language=(e("WHISPER_LANGUAGE") or "").strip() or None,
            default_retention=retention,
            worker_count=max(1, int(e("WORKER_COUNT", "1"))),
            admin_token=e("ADMIN_TOKEN", ""),
            trust_proxy=e("TRUST_PROXY", "false").lower() in ("1", "true", "yes"),
        )
