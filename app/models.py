"""Manage faster-whisper models in the Hugging Face cache: list / download / delete / redownload.

Safety: only repos that faster-whisper itself maps model names to (e.g. Systran/faster-whisper-base)
are ever listed or deleted - the shared HF cache may hold unrelated models.
"""
import fnmatch
import logging
import threading
import time
from pathlib import Path

log = logging.getLogger("models")
PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


class ModelBusy(Exception):
    pass


class ModelManager:
    def __init__(self, in_use, on_evict=lambda name: None):
        """in_use() -> set of model names a running job needs; on_evict(name) frees a loaded model."""
        self.in_use, self.on_evict = in_use, on_evict
        self.jobs: dict[str, dict] = {}   # name -> {state, error, expected, started}
        self._lock = threading.Lock()

    @staticmethod
    def _map() -> dict[str, str]:
        from faster_whisper.utils import _MODELS
        return dict(_MODELS)

    def names(self) -> list[str]:
        from faster_whisper import available_models
        return available_models()

    def _scan(self) -> dict:
        from huggingface_hub import scan_cache_dir
        try:
            return {r.repo_id: r for r in scan_cache_dir().repos if r.repo_type == "model"}
        except Exception:  # cache dir doesn't exist yet
            return {}

    @staticmethod
    def _partial_bytes(repo_dir: Path) -> int:
        blobs = repo_dir / "blobs"
        return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file()) if blobs.exists() else 0

    def list(self) -> list[dict]:
        mapping, cache, busy = self._map(), self._scan(), self.in_use()
        out = []
        for name in self.names():
            repo_id = mapping.get(name)
            repo = cache.get(repo_id)
            ready = bool(repo) and any(f.file_name == "model.bin" for rev in repo.revisions for f in rev.files)
            job = self.jobs.get(name, {})
            progress = None
            if job.get("state") == "downloading" and job.get("expected"):
                done = self._partial_bytes(Path(repo.repo_path)) if repo else self._partial_dir_bytes(repo_id)
                progress = min(done / job["expected"], 1.0)
            out.append({"name": name, "repo": repo_id, "downloaded": ready,
                        "size_bytes": repo.size_on_disk if repo and ready else 0,
                        "state": job.get("state", "idle"), "progress": progress, "error": job.get("error"),
                        "in_use": bool(self._aliases(name) & busy)})
        return out

    def _partial_dir_bytes(self, repo_id: str) -> int:
        from huggingface_hub.constants import HF_HUB_CACHE
        return self._partial_bytes(Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--")))

    def _aliases(self, name: str) -> set[str]:
        """Names sharing the same repo (e.g. 'large' and 'large-v3') - they share files on disk."""
        mp = self._map()
        return {n for n, r in mp.items() if r == mp.get(name)} | {name}

    def _check(self, name: str):
        if name not in self._map() or name not in self.names():
            raise ValueError(f"Unknown model {name!r}")
        for a in self._aliases(name):
            if self.jobs.get(a, {}).get("state") in ("downloading", "deleting"):
                raise ModelBusy(f"{name} is busy ({self.jobs[a]['state']}, via {a})")

    # ---- actions ----
    def download(self, name: str, then_delete_first=False):
        with self._lock:
            self._check(name)
            self.jobs[name] = {"state": "downloading", "error": None, "expected": None, "started": time.time()}
        threading.Thread(target=self._download, args=(name, then_delete_first), daemon=True).start()

    def _download(self, name, redo):
        try:
            if redo:
                self._delete(name)
            repo_id = self._map()[name]
            try:
                from huggingface_hub import HfApi
                info = HfApi().model_info(repo_id, files_metadata=True)
                self.jobs[name]["expected"] = sum(
                    s.size or 0 for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in PATTERNS))
            except Exception:  # progress just becomes indeterminate
                log.warning("could not fetch expected size for %s", name)
            from faster_whisper.utils import download_model
            download_model(name)
            self.jobs.pop(name, None)
            log.info("downloaded %s", name)
        except Exception as e:  # noqa: BLE001
            log.exception("download failed %s", name)
            self.jobs[name] = {"state": "error", "error": str(e)[:300]}

    def redownload(self, name: str):
        self._guard_in_use(name)
        self.download(name, then_delete_first=True)

    def _guard_in_use(self, name):
        used = self._aliases(name) & set(self.in_use())
        if used:
            raise ModelBusy(f"{name} shares files with {sorted(used)[0]}, which a recording is using right now")

    def delete(self, name: str):
        with self._lock:
            self._check(name)
            self._guard_in_use(name)
            self.jobs[name] = {"state": "deleting", "error": None}
        try:
            self._delete(name)
            self.jobs.pop(name, None)
        except Exception as e:  # noqa: BLE001
            self.jobs[name] = {"state": "error", "error": str(e)[:300]}
            raise

    def _delete(self, name):
        from huggingface_hub import scan_cache_dir
        repo_id = self._map()[name]               # only ever an faster-whisper repo
        for a in self._aliases(name):
            self.on_evict(a)
        try:
            repo = next((r for r in scan_cache_dir().repos if r.repo_id == repo_id and r.repo_type == "model"), None)
        except Exception:
            repo = None
        if repo:
            scan_cache_dir().delete_revisions(*[rev.commit_hash for rev in repo.revisions]).execute()
        log.info("deleted %s (%s)", name, repo_id)
