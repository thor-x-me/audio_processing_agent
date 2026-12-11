import hashlib
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel

from .config import RETENTION_CHOICES, Settings
from .db import Database
from .models import ModelBusy, ModelManager
from .transcriber import MODEL_CHOICES, TranscriberPool
from .worker import Workers

logging.basicConfig(level=logging.INFO)
CHUNK = 1024 * 1024
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".3gp", ".amr"}


def create_app(settings: Settings | None = None, transcriber=None) -> FastAPI:
    s = settings or Settings.from_env()
    s.audio_dir.mkdir(parents=True, exist_ok=True)
    db = Database(s.db_path)
    pool = transcriber or TranscriberPool(s)
    workers = Workers(s, db, pool)
    models = ModelManager(
        in_use=lambda: {r["requested_model"] or workers.current_model() for r in db.list_recordings(status="processing")},
        on_evict=lambda n: pool.evict(n) if hasattr(pool, "evict") else None)

    @asynccontextmanager
    async def lifespan(app):
        workers.start()
        yield
        workers.stop()

    app = FastAPI(title="Audio Processing Agent", lifespan=lifespan)
    app.state.db, app.state.workers, app.state.settings, app.state.models = db, workers, s, models

    # ---------- auth ----------
    def client_key(x_api_key: str | None = Header(default=None),
                   authorization: str | None = Header(default=None)):
        key = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
        row = db.verify_api_key(key) if key else None
        if not row:
            raise HTTPException(401, "Invalid or missing API key")
        return row

    def admin(x_admin_token: str | None = Header(default=None)):
        if not s.admin_token:
            raise HTTPException(503, "Admin API disabled (set ADMIN_TOKEN)")
        if not x_admin_token or not secrets.compare_digest(x_admin_token, s.admin_token):
            raise HTTPException(401, "Invalid admin token")

    def client_ip(req: Request) -> str | None:
        if s.trust_proxy and (xff := req.headers.get("x-forwarded-for")):
            return xff.split(",")[0].strip()
        return req.client.host if req.client else None

    def public(r: dict, with_segments=False) -> dict:
        out = {k: v for k, v in r.items() if k not in ("stored_path", "segments_json")}
        if with_segments:
            out["segments"] = json.loads(r["segments_json"]) if r.get("segments_json") else []
            out["transcripts"] = [{**{k: v for k, v in x.items() if k != "segments_json"},
                                   "segments": json.loads(x["segments_json"] or "[]")}
                                  for x in db.list_transcripts(r["file_id"])]
        return out

    # ---------- client endpoints ----------
    @app.get("/health")
    def health():
        return {"ok": True, "queue": db.stats()}

    @app.post("/upload", status_code=202)
    async def upload(request: Request, file: UploadFile, key=Depends(client_key)):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > s.max_upload_bytes + 64 * 1024:
            raise HTTPException(413, f"File exceeds {s.max_upload_bytes // 1024 // 1024} MB limit")
        name = Path(file.filename or "audio").name
        ext = Path(name).suffix.lower()
        ctype = file.content_type or ""
        if ext not in AUDIO_EXTS:
            if not ctype.startswith(("audio/", "video/")):
                raise HTTPException(415, "Unsupported file type")
            ext = ".bin"
        file_id = uuid.uuid4().hex
        dest = s.audio_dir / f"{file_id}{ext}"
        size, h = 0, hashlib.sha256()
        try:
            with open(dest, "wb") as out:
                while chunk := await file.read(CHUNK):
                    size += len(chunk)
                    if size > s.max_upload_bytes:
                        raise HTTPException(413, f"File exceeds {s.max_upload_bytes // 1024 // 1024} MB limit")
                    h.update(chunk); out.write(chunk)
            if size == 0:
                raise HTTPException(400, "Empty file")
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        db.insert_recording(
            file_id=file_id, api_key_id=key["id"], original_filename=name, content_type=file.content_type,
            size_bytes=size, sha256=h.hexdigest(), stored_path=str(dest), client_ip=client_ip(request),
            user_agent=request.headers.get("user-agent"), received_at=time.time())
        workers.notify()
        return {"file_id": file_id, "status": "queued", "size_bytes": size}

    @app.get("/recordings")
    def my_recordings(status: str | None = None, limit: int = Query(50, le=500), offset: int = 0,
                      key=Depends(client_key)):
        return [public(r) for r in db.list_recordings(key["id"], status, limit, offset)]

    @app.get("/recordings/{file_id}")
    def my_recording(file_id: str, key=Depends(client_key)):
        r = db.get_recording(file_id)
        if not r or r["api_key_id"] != key["id"]:
            raise HTTPException(404, "Not found")
        return public(r, with_segments=True)

    # ---------- admin endpoints ----------
    class NewKey(BaseModel):
        name: str

    @app.post("/admin/keys", dependencies=[Depends(admin)])
    def create_key(body: NewKey):
        key_id, key = db.create_api_key(body.name)
        return {"id": key_id, "name": body.name, "api_key": key,
                "note": "Shown once. Give it to the client; it cannot be retrieved later."}

    @app.get("/admin/keys", dependencies=[Depends(admin)])
    def list_keys():
        return db.list_api_keys()

    @app.delete("/admin/keys/{key_id}", dependencies=[Depends(admin)])
    def revoke_key(key_id: str):
        if not db.revoke_api_key(key_id):
            raise HTTPException(404, "Key not found or already revoked")
        return {"revoked": key_id}

    @app.get("/admin/recordings", dependencies=[Depends(admin)])
    def all_recordings(status: str | None = None, api_key_id: str | None = None,
                       limit: int = Query(50, le=500), offset: int = 0):
        return [public(r) for r in db.list_recordings(api_key_id, status, limit, offset)]

    @app.get("/admin/recordings/{file_id}", dependencies=[Depends(admin)])
    def one_recording(file_id: str):
        r = db.get_recording(file_id)
        if not r:
            raise HTTPException(404, "Not found")
        return public(r, with_segments=True)

    class Retention(BaseModel):
        audio_retention: str

    @app.get("/admin/settings", dependencies=[Depends(admin)])
    def get_settings():
        return {"audio_retention": workers.current_retention(), "choices": list(RETENTION_CHOICES),
                "whisper_model": workers.current_model(), "model_choices": MODEL_CHOICES, "whisper_backend": s.whisper_backend}

    @app.put("/admin/settings/retention", dependencies=[Depends(admin)])
    def set_retention(body: Retention):
        if body.audio_retention not in RETENTION_CHOICES:
            raise HTTPException(422, f"Must be one of {list(RETENTION_CHOICES)}")
        db.set_setting("audio_retention", body.audio_retention)
        return {"audio_retention": body.audio_retention}

    class Model(BaseModel):
        model: str

    @app.put("/admin/settings/model", dependencies=[Depends(admin)])
    def set_model(body: Model):
        if not body.model.strip():
            raise HTTPException(422, "model required")
        db.set_setting("whisper_model", body.model.strip())
        return {"whisper_model": body.model.strip()}

    class Retranscribe(BaseModel):
        model: str | None = None  # default: current model

    @app.post("/admin/recordings/{file_id}/retranscribe", status_code=202, dependencies=[Depends(admin)])
    def retranscribe(file_id: str, body: Retranscribe = Retranscribe()):
        r = db.get_recording(file_id)
        if not r:
            raise HTTPException(404, "Not found")
        if r["audio_deleted_at"]:
            raise HTTPException(409, "Audio already deleted by retention policy; cannot re-transcribe")
        if not db.requeue(file_id, body.model):
            raise HTTPException(409, "Recording is still queued/processing")
        workers.notify()
        return {"file_id": file_id, "status": "queued", "model": body.model or workers.current_model()}

    def model_action(fn, name):
        try:
            fn(name)
        except ModelBusy as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(404, str(e))
        return {"model": name, "ok": True}

    @app.get("/admin/models", dependencies=[Depends(admin)])
    def list_models():
        return models.list()

    @app.post("/admin/models/{name}/download", status_code=202, dependencies=[Depends(admin)])
    def download_model(name: str):
        return model_action(models.download, name)

    @app.post("/admin/models/{name}/redownload", status_code=202, dependencies=[Depends(admin)])
    def redownload_model(name: str):
        return model_action(models.redownload, name)

    @app.delete("/admin/models/{name}", dependencies=[Depends(admin)])
    def delete_model(name: str):
        return model_action(models.delete, name)

    from .ui import mount
    mount(app, db, workers, s, models)
    return app
