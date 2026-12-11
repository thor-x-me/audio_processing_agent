import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def env(tmp_path):
    s = Settings(data_dir=tmp_path, max_upload_bytes=1024 * 1024, whisper_backend="dummy", whisper_model="tiny",
                 whisper_device="auto", whisper_compute_type="default", whisper_language=None,
                 default_retention="24h", worker_count=1, admin_token="adm", trust_proxy=False)
    app = create_app(s)
    with TestClient(app) as c:
        yield c, app, s


def key(app):
    return app.state.db.create_api_key("t")[1]


def wait_done(c, k, fid):
    for _ in range(50):
        r = c.get(f"/recordings/{fid}", headers={"X-API-Key": k}).json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.1)
    raise AssertionError("timeout")


def up(c, k, data=b"RIFFxxxx", name="a.wav", ctype="audio/wav"):
    return c.post("/upload", headers={"X-API-Key": k}, files={"file": (name, data, ctype)})


def test_auth_required(env):
    c, app, _ = env
    assert up(c, "bad").status_code == 401
    assert c.post("/upload", files={"file": ("a.wav", b"x", "audio/wav")}).status_code == 401
    assert c.get("/upload").status_code == 405  # client's "test connection" accepts 405


def test_upload_and_transcribe(env):
    c, app, _ = env
    k = key(app)
    r = up(c, k); assert r.status_code == 202
    rec = wait_done(c, k, r.json()["file_id"])
    assert rec["transcript"] == "dummy transcript" and rec["model_used"] == "dummy:tiny"
    assert rec["progress"] == 1.0
    assert rec["client_ip"] and rec["sha256"] and rec["transcribed_at"] and "stored_path" not in rec


def test_size_limit_and_type(env):
    c, app, _ = env
    k = key(app)
    assert up(c, k, b"x" * (1024 * 1024 + 1)).status_code == 413
    assert up(c, k, b"x", "a.txt", "text/plain").status_code == 415
    assert list((env[2].audio_dir).iterdir()) == []


def test_revoked_key_and_isolation(env):
    c, app, _ = env
    k1, k2 = key(app), key(app)
    fid = up(c, k1).json()["file_id"]
    assert c.get(f"/recordings/{fid}", headers={"X-API-Key": k2}).status_code == 404
    kid = app.state.db.list_api_keys()[0]["id"]
    app.state.db.revoke_api_key(kid)
    assert up(c, k1).status_code == 401


def test_admin_and_retention(env):
    c, app, s = env
    H = {"X-Admin-Token": "adm"}
    assert c.get("/admin/keys").status_code == 401
    k = c.post("/admin/keys", json={"name": "x"}, headers=H).json()["api_key"]
    fid = up(c, k).json()["file_id"]
    wait_done(c, k, fid)
    assert len(c.get("/admin/recordings", headers=H).json()) == 1
    w = app.state.workers
    assert w.sweep_once() == 0                       # too fresh
    assert w.sweep_once(now=time.time() + 25 * 3600) == 1   # past 24h
    assert c.get(f"/admin/recordings/{fid}", headers=H).json()["audio_deleted_at"]
    assert c.put("/admin/settings/retention", json={"audio_retention": "never"}, headers=H).status_code == 200
    assert w.sweep_once(now=time.time() + 99 * 86400) == 0
    assert c.put("/admin/settings/retention", json={"audio_retention": "5d"}, headers=H).status_code == 422


def test_model_setting_and_retranscribe(env):
    c, app, s = env
    H = {"X-Admin-Token": "adm"}
    k = key(app)
    fid = up(c, k).json()["file_id"]
    assert wait_done(c, k, fid)["model_used"] == "dummy:tiny"
    assert c.put("/admin/settings/model", json={"model": "small"}, headers=H).status_code == 200
    assert c.get("/admin/settings", headers=H).json()["whisper_model"] == "small"
    assert c.post(f"/admin/recordings/{fid}/retranscribe", json={"model": "medium"}, headers=H).status_code == 202
    for _ in range(50):
        r = c.get(f"/admin/recordings/{fid}", headers=H).json()
        if r["status"] == "done" and r["model_used"] == "dummy:medium":
            break
        time.sleep(0.1)
    assert r["model_used"] == "dummy:medium"
    assert [v["model_used"] for v in r["transcripts"]] == ["dummy:tiny", "dummy:medium"]  # history kept
    app.state.workers.sweep_once(now=time.time() + 25 * 3600)
    assert c.post(f"/admin/recordings/{fid}/retranscribe", headers=H).status_code == 409  # audio gone
    assert c.post("/admin/recordings/nope/retranscribe", headers=H).status_code == 404


def test_model_endpoints(env):
    c, app, s = env
    H = {"X-Admin-Token": "adm"}
    assert c.get("/admin/models").status_code == 401
    ms = c.get("/admin/models", headers=H).json()
    assert {"name", "downloaded", "size_bytes", "state", "progress", "in_use"} <= set(ms[0])
    assert c.delete("/admin/models/not-a-model", headers=H).status_code == 404
    assert c.post("/admin/models/..%2Fetc/download", headers=H).status_code == 404


def test_resolve_device(monkeypatch):
    import platform
    from app.transcriber import resolve_device
    monkeypatch.setattr(platform, "system", lambda: "Darwin"); monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert resolve_device("auto", "default") == [("mps", "float16"), ("cpu", "int8")]   # GPU first, CPU fallback
    assert resolve_device("cpu", "default") == [("cpu", "default")]                      # explicit choice respected
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert resolve_device("auto", "default") == [("auto", "default")]
