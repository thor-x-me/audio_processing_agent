"""Admin dashboard (NiceGUI), mounted at /ui. Login = ADMIN_TOKEN."""
import json
import time
import secrets
from datetime import datetime

from nicegui import app as store, ui

from .config import RETENTION_CHOICES


def ts(x):
    return datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S") if x else "-"


def model_options(models, *selected):
    """All known model names plus any currently selected value (e.g. a custom path), so ui.select never rejects it."""
    opts = list(models.names())
    return opts + [x for x in dict.fromkeys(selected) if x and x not in opts]


def mount(app, db, workers, s, models):
    @ui.page("/")
    def dashboard():
        if not s.admin_token:
            return ui.label("Set ADMIN_TOKEN in .env to enable the dashboard.").classes("m-8")
        if not store.storage.user.get("auth"):
            def login():
                if secrets.compare_digest(pw.value, s.admin_token):
                    store.storage.user["auth"] = True; ui.navigate.reload()
                else:
                    ui.notify("Wrong token", color="negative")
            with ui.card().classes("absolute-center"):
                ui.label("Audio Processing Agent").classes("text-h6")
                pw = ui.input("Admin token", password=True, password_toggle_button=True).on("keydown.enter", login)
                ui.button("Login", on_click=login)
            return

        # ---- recordings ----
        rec_cols = [{"name": n, "label": l, "field": n, "align": "left", "sortable": True} for n, l in
                    [("received", "Received"), ("name", "File"), ("status", "Status"), ("size", "MB"),
                     ("ip", "IP"), ("model", "Model"), ("lang", "Lang"), ("text", "Transcript")]]

        def show(row):
            r = db.get_recording(row["id"])
            with ui.dialog() as d, ui.card().classes("w-[60rem] max-w-full"):
                ui.label(r["original_filename"]).classes("text-h6")
                ui.json_editor({"content": {"json": {k: v for k, v in r.items()
                                if k not in ("segments_json", "transcript", "stored_path")}}}).classes("w-full")
                versions = db.list_transcripts(r["file_id"])
                ui.label(f"Transcripts ({len(versions)} version{'s' if len(versions) != 1 else ''}, oldest first)"
                         ).classes("text-subtitle1")
                if r["error"]:
                    ui.label(f"Last error: {r['error']}").classes("text-negative")
                with ui.row().classes("w-full no-wrap overflow-auto"):
                    for v in versions:
                        with ui.card().classes("min-w-[18rem] flex-1"):
                            ui.label(v["model_used"]).classes("text-bold")
                            ui.label(f"{ts(v['transcribed_at'])} · {v['processing_time_sec']}s · {v['language']}"
                                     ).classes("text-caption")
                            ui.label(v["transcript"] or "(empty)")
                            with ui.expansion("Segments").classes("w-full"):
                                for g in json.loads(v["segments_json"] or "[]"):
                                    ui.label(f"[{g['start']}s] {g['text']}").classes("text-caption")
                if not versions:
                    ui.label("(pending)")
                with ui.row().classes("items-center"):
                    m = ui.select(model_options(models, workers.current_model()), value=workers.current_model(), label="Model",
                                  new_value_mode="add-unique").classes("w-48")

                    def rerun():
                        if db.requeue(r["file_id"], m.value):
                            workers.notify(); ui.notify(f"Queued with {m.value}"); d.close()
                        else:
                            ui.notify("Can't re-run: still processing, or audio already deleted", color="negative")
                    ui.button("Re-transcribe", on_click=rerun).set_enabled(
                        not r["audio_deleted_at"] and r["status"] in ("done", "failed"))
                ui.button("Close", on_click=d.close)
            d.open()

        # ---- tabs ----
        with ui.tabs().classes("w-full") as tabs:
            tq, t1, t2, tm, t3 = ui.tab("Queue"), ui.tab("Recordings"), ui.tab("API keys"), ui.tab("Models"), ui.tab("Settings")
        with ui.tab_panels(tabs, value=tq).classes("w-full"):
            with ui.tab_panel(tq):
                @ui.refreshable
                def queue_view():
                    active = db.list_recordings(status="processing")
                    waiting = sorted(db.list_recordings(status="queued", limit=500), key=lambda r: r["received_at"])
                    ui.label(f"{len(active)} processing · {len(waiting)} waiting").classes("text-subtitle1")
                    if not active:
                        ui.label("Worker is idle").classes("text-grey")
                    for r in active:
                        el = time.time() - (r["started_at"] or time.time())
                        p = r["progress"] or 0
                        eta = f" · ~{int(el / p * (1 - p))}s left (updates per 30s window)" if p > 0.02 else " · waiting for first segment (loading model; big models are slow on CPU)"
                        with ui.card().classes("w-full"):
                            ui.label(f"{r['original_filename']}  ({r['size_bytes'] / 1e6:.1f} MB)").classes("text-bold")
                            ui.label(f"Model: {r['requested_model'] or workers.current_model()} · "
                                     f"audio {int(r['audio_duration_sec'] or 0)}s · running {int(el)}s{eta}"
                                     f" · attempt {r['attempts']}").classes("text-caption")
                            ui.linear_progress(value=p, show_value=False).props("size=18px instant-feedback")
                            ui.label(f"{p:.0%}")
                    if waiting:
                        ui.table(columns=[{"name": n, "label": l, "field": n, "align": "left"} for n, l in
                                          [("pos", "#"), ("name", "File"), ("size", "MB"), ("waiting", "Waiting"),
                                           ("model", "Model"), ("ip", "IP")]],
                                 rows=[{"pos": i + 1, "name": r["original_filename"], "size": round(r["size_bytes"] / 1e6, 2),
                                        "waiting": f"{int(time.time() - r['received_at'])}s",
                                        "model": r["requested_model"] or workers.current_model(), "ip": r["client_ip"]}
                                       for i, r in enumerate(waiting)], row_key="pos").classes("w-full")
                queue_view()
                ui.timer(1, queue_view.refresh)
            with ui.tab_panel(t1):
                stats = ui.label()
                table = ui.table(columns=rec_cols, rows=[], row_key="id", pagination=15).classes("w-full")
                table.on("rowClick", lambda e: show(e.args[1]))

                def refresh_recs():
                    stats.text = "  ".join(f"{k}: {v}" for k, v in db.stats().items()) or "No recordings yet"
                    table.rows = [{"id": r["file_id"], "received": ts(r["received_at"]), "name": r["original_filename"],
                                   "status": r["status"], "size": round(r["size_bytes"] / 1e6, 2), "ip": r["client_ip"],
                                   "model": r["model_used"] or "-", "lang": r["language"] or "-",
                                   "text": (r["transcript"] or r["error"] or "")[:80]}
                                  for r in db.list_recordings(limit=500)]
                ui.timer(3, refresh_recs)

            with ui.tab_panel(t2):
                key_cols = [{"name": n, "label": n.replace("_", " ").title(), "field": n, "align": "left"}
                            for n in ("name", "key_prefix", "created", "last_used", "state", "id")]
                keys = ui.table(columns=key_cols, rows=[], row_key="id", selection="single").classes("w-full")

                def refresh_keys():
                    keys.rows = [{"id": k["id"], "name": k["name"], "key_prefix": k["key_prefix"] + "…",
                                  "created": ts(k["created_at"]), "last_used": ts(k["last_used_at"]),
                                  "state": "revoked" if k["revoked_at"] else "active"} for k in db.list_api_keys()]

                def create():
                    if not name.value:
                        return ui.notify("Enter a name", color="warning")
                    _, key = db.create_api_key(name.value); name.value = ""; refresh_keys()
                    with ui.dialog(value=True) as d, ui.card():
                        ui.label("Copy this key now - it is shown only once").classes("text-negative")
                        ui.code(key); ui.button("Done", on_click=d.close)

                def revoke():
                    for r in keys.selected:
                        db.revoke_api_key(r["id"])
                    keys.selected.clear(); refresh_keys()

                with ui.row().classes("items-center"):
                    name = ui.input("New key name")
                    ui.button("Create key", on_click=create)
                    ui.button("Revoke selected", color="negative", on_click=revoke)
                refresh_keys()

            with ui.tab_panel(tm):
                summary = ui.label().classes("text-subtitle1")
                ui.label("Stored in the Hugging Face cache. Only faster-whisper models are touched - "
                         "other models in that cache are never deleted.").classes("text-caption")
                mrows = {}

                def act(fn, n):
                    try:
                        fn(n)
                    except Exception as e:  # noqa: BLE001
                        ui.notify(str(e), color="negative")

                def ask_delete(n):
                    with ui.dialog() as d, ui.card():
                        ui.label(f"Delete model '{n}' from disk? It can be downloaded again later.")
                        with ui.row():
                            ui.button("Cancel", on_click=d.close)
                            ui.button("Delete", color="negative", on_click=lambda: (act(models.delete, n), d.close()))
                    d.open()

                for mn in models.names():
                    with ui.row().classes("items-center w-full no-wrap"):
                        ui.label(mn).classes("w-44 text-bold")
                        st = ui.label().classes("w-72")
                        pb = ui.linear_progress(value=0, show_value=False).classes("w-32")
                        bd = ui.button("Download", on_click=lambda n=mn: act(models.download, n)).props("dense")
                        br = ui.button("Redownload", on_click=lambda n=mn: act(models.redownload, n)).props("dense outline")
                        bx = ui.button("Delete", color="negative", on_click=lambda n=mn: ask_delete(n)).props("dense outline")
                        bu = ui.button("Use", on_click=lambda n=mn: (db.set_setting("whisper_model", n),
                                       ui.notify(f"Default model: {n}"))).props("dense outline")
                    mrows[mn] = (st, pb, bd, br, bx, bu)

                def tick():
                    ms = models.list()
                    have = [m for m in ms if m["downloaded"]]
                    summary.text = (f"{len(have)} of {len(ms)} downloaded · "
                                    f"{sum(m['size_bytes'] for m in have) / 1e9:.1f} GB on disk · "
                                    f"default: {workers.current_model()}")
                    for m in ms:
                        st, pb, bd, br, bx, bu = mrows[m["name"]]
                        busy = m["state"] in ("downloading", "deleting")
                        pct = f" {m['progress']:.0%}" if m["progress"] is not None else ""
                        st.text = (f"{m['state'].title()}{pct}" if busy else
                                   f"Error: {m['error']}" if m["state"] == "error" else
                                   f"Downloaded · {m['size_bytes'] / 1e6:,.0f} MB" + (" · in use" if m["in_use"] else "")
                                   if m["downloaded"] else "Not downloaded")
                        pb.set_visibility(busy); pb.value = m["progress"] or 0
                        bd.set_visibility(not m["downloaded"] and not busy)
                        for b in (br, bx):
                            b.set_visibility(m["downloaded"] and not busy); b.set_enabled(not m["in_use"])
                        bu.set_enabled(m["downloaded"] and m["name"] != workers.current_model())
                ui.timer(2, tick)

            with ui.tab_panel(t3):
                ui.label("Delete audio after upload").classes("text-subtitle1")
                ui.toggle(list(RETENTION_CHOICES), value=workers.current_retention(),
                          on_change=lambda e: (db.set_setting("audio_retention", e.value), ui.notify("Saved")))
                ui.label("Whisper model for new recordings").classes("text-subtitle1 q-mt-md")
                ui.select(model_options(models, workers.current_model()), value=workers.current_model(), new_value_mode="add-unique",
                          on_change=lambda e: (db.set_setting("whisper_model", e.value), ui.notify(f"Model: {e.value}"))
                          ).classes("w-64")
                ui.label(f"Backend: {s.whisper_backend}   Workers: {s.worker_count}   "
                         f"Max upload: {s.max_upload_bytes // 2**20} MB").classes("q-mt-md")
                ui.button("Logout", on_click=lambda: (store.storage.user.clear(), ui.navigate.reload()))

    ui.run_with(app, mount_path="/ui", storage_secret=s.admin_token or "unset")
