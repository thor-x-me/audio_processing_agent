"""Queue workers (DB-backed, survives restarts) + retention sweeper."""
import json
import logging
import os
import threading
import time

from .config import RETENTION_CHOICES

log = logging.getLogger("worker")
MAX_ATTEMPTS = 3


class Workers:
    def __init__(self, settings, db, pool):
        self.s, self.db, self.pool = settings, db, pool
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self):
        self.db.requeue_stuck()
        for i in range(self.s.worker_count):
            self._threads.append(threading.Thread(target=self._loop, name=f"worker-{i}", daemon=True))
        self._threads.append(threading.Thread(target=self._sweeper, name="retention", daemon=True))
        for t in self._threads:
            t.start()

    def stop(self):
        self._stop.set(); self._wake.set()
        for t in self._threads:
            t.join(timeout=5)

    def notify(self):
        self._wake.set()

    def _loop(self):
        while not self._stop.is_set():
            job = self.db.claim_next()
            if not job:
                self._wake.wait(timeout=5); self._wake.clear()
                continue
            self.process(job)

    def process(self, job):
        fid, t0 = job["file_id"], time.time()
        try:
            if not job["stored_path"] or not os.path.exists(job["stored_path"]):
                raise FileNotFoundError("audio file missing from storage")
            last = [0.0]

            def progress(frac, duration):  # throttled to ~2 DB writes/sec
                if time.time() - last[0] >= 0.5:
                    last[0] = time.time()
                    self.db.update_recording(fid, progress=round(frac, 3), audio_duration_sec=duration)
            r = self.pool.get(job.get("requested_model") or self.current_model()).transcribe(job["stored_path"], progress)
            res = dict(transcript=r.text, segments_json=json.dumps(r.segments), language=r.language,
                       language_probability=r.language_probability, audio_duration_sec=r.duration,
                       model_used=r.model, transcribed_at=time.time(), processing_time_sec=round(time.time() - t0, 3))
            self.db.add_transcript(fid, **res)  # every run is kept as a version
            self.db.update_recording(fid, status="done", error=None, requested_model=None, progress=1.0, **res)  # latest
            log.info("transcribed %s", fid)
        except Exception as e:  # noqa: BLE001
            log.exception("failed %s", fid)
            final = job["attempts"] + 1 >= MAX_ATTEMPTS or isinstance(e, FileNotFoundError)
            self.db.update_recording(fid, status="failed" if final else "queued", error=str(e)[:500])

    def current_model(self) -> str:
        return self.db.get_setting("whisper_model", self.s.whisper_model)

    def current_retention(self) -> str:
        return self.db.get_setting("audio_retention", self.s.default_retention)

    def sweep_once(self, now=None) -> int:
        secs = RETENTION_CHOICES.get(self.current_retention())
        if secs is None:
            return 0
        n = 0
        for r in self.db.due_for_deletion((now or time.time()) - secs):
            try:
                if r["stored_path"] and os.path.exists(r["stored_path"]):
                    os.remove(r["stored_path"])
                self.db.update_recording(r["file_id"], audio_deleted_at=time.time())
                n += 1
            except OSError:
                log.exception("could not delete %s", r["file_id"])
        return n

    def _sweeper(self):
        while not self._stop.wait(60):
            self.sweep_once()
