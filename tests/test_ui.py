"""Drives the real dashboard with NiceGUI's simulated user (no browser needed)."""
import asyncio

import pytest
from nicegui import ui
from nicegui.testing import User

from app.config import Settings
from app.main import create_app

pytest_plugins = ["nicegui.testing.user_plugin"]


@pytest.fixture
def seeded(tmp_path):
    s = Settings(data_dir=tmp_path, max_upload_bytes=1 << 20, whisper_backend="dummy", whisper_model="tiny",
                 whisper_device="auto", whisper_compute_type="default", whisper_language=None,
                 default_retention="24h", worker_count=1, admin_token="adm", trust_proxy=False)
    app = create_app(s)
    return app, s


async def test_dialog_opens_with_unlisted_default_model(user: User, seeded):
    app, s = seeded
    db = app.state.db
    db.set_setting("whisper_model", "large")        # a valid alias that was missing from the old option list
    kid, key = db.create_api_key("t")
    p = s.audio_dir / "a.wav"; p.write_bytes(b"x")
    db.insert_recording(file_id="f1", api_key_id=kid, original_filename="a.wav", size_bytes=1, sha256="x",
                        stored_path=str(p), received_at=1.0, status="done")
    db.add_transcript("f1", model_used="dummy:tiny", transcript="hello", segments_json="[]")
    await user.open("/")
    user.find("Admin token").type("adm").trigger("keydown.enter")
    await user.should_see("Recordings")
    user.find("Recordings").click()
    await asyncio.sleep(3.5)                               # recordings table fills on a 3s timer
    row = {"id": "f1"}
    user.find(ui.table).trigger("rowClick", [{}, row])     # click the recording row
    await user.should_see("Re-transcribe")                 # dialog built (crashed before the fix)
    await user.should_see("hello")                         # its transcript version is shown
    user.find("Re-transcribe").click()
    await user.should_see("Queued with large")
    assert db.get_recording("f1")["status"] == "queued" and db.get_recording("f1")["requested_model"] == "large"
