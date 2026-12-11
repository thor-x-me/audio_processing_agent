"""SQLite storage: api keys, recordings (= queue + transcripts), settings."""
import hashlib
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL,
    revoked_at REAL,
    last_used_at REAL
);
CREATE TABLE IF NOT EXISTS recordings (
    file_id TEXT PRIMARY KEY,
    api_key_id TEXT NOT NULL REFERENCES api_keys(id),
    original_filename TEXT,
    content_type TEXT,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    stored_path TEXT,
    client_ip TEXT,
    user_agent TEXT,
    received_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',   -- queued | processing | done | failed
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    started_at REAL,
    transcript TEXT,
    segments_json TEXT,
    language TEXT,
    language_probability REAL,
    audio_duration_sec REAL,
    model_used TEXT,
    transcribed_at REAL,
    processing_time_sec REAL,
    audio_deleted_at REAL,
    requested_model TEXT,
    progress REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_rec_status ON recordings(status, received_at);
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id TEXT NOT NULL REFERENCES recordings(file_id),
    model_used TEXT, transcript TEXT, segments_json TEXT,
    language TEXT, language_probability REAL, audio_duration_sec REAL,
    transcribed_at REAL, processing_time_sec REAL
);
CREATE INDEX IF NOT EXISTS idx_tr_file ON transcripts(file_id, transcribed_at);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)
            have = [r["name"] for r in c.execute("PRAGMA table_info(recordings)")]
            if "requested_model" not in have:
                c.execute("ALTER TABLE recordings ADD COLUMN requested_model TEXT")  # upgrade old DBs
            if "progress" not in have:
                c.execute("ALTER TABLE recordings ADD COLUMN progress REAL NOT NULL DEFAULT 0")
                c.execute("UPDATE recordings SET progress=1 WHERE status='done'")
            c.execute("INSERT INTO transcripts(file_id,model_used,transcript,segments_json,language,"
                      "language_probability,audio_duration_sec,transcribed_at,processing_time_sec) "
                      "SELECT file_id,model_used,transcript,segments_json,language,language_probability,"
                      "audio_duration_sec,transcribed_at,processing_time_sec FROM recordings "
                      "WHERE status='done' AND transcript IS NOT NULL "
                      "AND file_id NOT IN (SELECT file_id FROM transcripts)")  # backfill history

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
        finally:
            c.close()

    # ---- api keys ----
    def create_api_key(self, name: str) -> tuple[str, str]:
        """Returns (key_id, plaintext_key). Plaintext is never stored."""
        key = "ak_" + secrets.token_urlsafe(32)
        key_id = uuid.uuid4().hex[:12]
        with self.conn() as c:
            c.execute(
                "INSERT INTO api_keys(id,name,key_prefix,key_hash,created_at) VALUES(?,?,?,?,?)",
                (key_id, name, key[:10], hash_key(key), time.time()),
            )
        return key_id, key

    def verify_api_key(self, key: str):
        with self.conn() as c:
            row = c.execute(
                "SELECT * FROM api_keys WHERE key_hash=? AND revoked_at IS NULL", (hash_key(key),)
            ).fetchone()
            if row:
                c.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (time.time(), row["id"]))
            return row

    def list_api_keys(self):
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT id,name,key_prefix,created_at,revoked_at,last_used_at FROM api_keys ORDER BY created_at")]

    def revoke_api_key(self, key_id: str) -> bool:
        with self.conn() as c:
            cur = c.execute("UPDATE api_keys SET revoked_at=? WHERE id=? AND revoked_at IS NULL",
                            (time.time(), key_id))
            return cur.rowcount > 0

    # ---- recordings ----
    def insert_recording(self, **f):
        cols = ",".join(f)
        with self.conn() as c:
            c.execute(f"INSERT INTO recordings({cols}) VALUES({','.join('?' * len(f))})", tuple(f.values()))

    def get_recording(self, file_id: str):
        with self.conn() as c:
            r = c.execute("SELECT * FROM recordings WHERE file_id=?", (file_id,)).fetchone()
            return dict(r) if r else None

    def list_recordings(self, api_key_id=None, status=None, limit=50, offset=0):
        q, args = "SELECT * FROM recordings WHERE 1=1", []
        if api_key_id:
            q += " AND api_key_id=?"; args.append(api_key_id)
        if status:
            q += " AND status=?"; args.append(status)
        q += " ORDER BY received_at DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args)]

    def claim_next(self):
        """Atomically take the oldest queued recording (safe with several workers)."""
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            r = c.execute("SELECT * FROM recordings WHERE status='queued' "
                          "ORDER BY received_at LIMIT 1").fetchone()
            if r:
                c.execute("UPDATE recordings SET status='processing', started_at=?, progress=0, attempts=attempts+1 "
                          "WHERE file_id=?", (time.time(), r["file_id"]))
            c.execute("COMMIT")
            return dict(r) if r else None

    def requeue_stuck(self):
        """On startup: anything left 'processing' by a crash goes back to the queue."""
        with self.conn() as c:
            c.execute("UPDATE recordings SET status='queued' WHERE status='processing'")

    def update_recording(self, file_id: str, **f):
        sets = ",".join(f"{k}=?" for k in f)
        with self.conn() as c:
            c.execute(f"UPDATE recordings SET {sets} WHERE file_id=?", (*f.values(), file_id))

    def add_transcript(self, file_id: str, **f):
        cols = ",".join(f)
        with self.conn() as c:
            c.execute(f"INSERT INTO transcripts(file_id,{cols}) VALUES(?,{','.join('?' * len(f))})",
                      (file_id, *f.values()))

    def list_transcripts(self, file_id: str):
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM transcripts WHERE file_id=? ORDER BY transcribed_at", (file_id,))]

    def requeue(self, file_id: str, model: str | None) -> bool:
        """Re-run transcription (optionally with a specific model). Not while queued/processing."""
        with self.conn() as c:
            cur = c.execute("UPDATE recordings SET status='queued', requested_model=?, error=NULL, attempts=0, progress=0 "
                            "WHERE file_id=? AND status IN ('done','failed') AND audio_deleted_at IS NULL",
                            (model, file_id))
            return cur.rowcount > 0

    def due_for_deletion(self, cutoff: float):
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT file_id, stored_path FROM recordings WHERE audio_deleted_at IS NULL "
                "AND status IN ('done','failed') AND received_at<=?", (cutoff,))]

    def stats(self):
        with self.conn() as c:
            return {r["status"]: r["n"] for r in c.execute(
                "SELECT status, COUNT(*) n FROM recordings GROUP BY status")}

    # ---- settings ----
    def get_setting(self, key: str, default=None):
        with self.conn() as c:
            r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            return r["value"] if r else default

    def set_setting(self, key: str, value: str):
        with self.conn() as c:
            c.execute("INSERT INTO settings(key,value) VALUES(?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
