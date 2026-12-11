# Audio Processing Agent

Receives audio from the Listening_Agent Android client, queues it, transcribes it with Whisper, stores
transcripts + metadata in SQLite, and deletes the audio per a retention policy.

## Run
```bash
brew install ffmpeg                       # required for decoding
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                      # set ADMIN_TOKEN, WHISPER_MODEL, ...
.venv/bin/python -m app.cli create-key "my-phone"     # prints the API key ONCE
.venv/bin/uvicorn app.server:app --host 0.0.0.0 --port 8000
```
In the app: Endpoint URL `http://<host>:8000/upload`, header `X-API-Key`, key = the generated one.
(Use HTTPS via a reverse proxy in production; then set `TRUST_PROXY=true` so the real client IP is logged.)

## API
| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /upload` (multipart field `file`, max 100 MB) | `X-API-Key` or `Authorization: Bearer` | Save + enqueue. Returns `202 {file_id}` |
| `GET /recordings`, `GET /recordings/{id}` | API key | Caller's own recordings / transcript + segments |
| `GET /health` | none | Queue counts |
| `POST/GET/DELETE /admin/keys[/{id}]` | `X-Admin-Token` | Create / list / revoke keys |
| `GET /admin/recordings[/{id}]` | admin | All recordings (filter `status`, `api_key_id`) |
| `GET /admin/settings`, `PUT /admin/settings/retention` | admin | Change retention at runtime |

## Behaviour
- **Keys**: generated only on this server (CLI or admin API); only a SHA-256 hash is stored.
- **Queue**: persisted in SQLite (`queued → processing → done|failed`), FIFO, `WORKER_COUNT` workers
  (default 1 = one at a time). Survives restarts; 3 attempts per file.
- **Whisper**: `WHISPER_MODEL` (tiny…large-v3 or a path), `WHISPER_DEVICE`, `WHISPER_COMPUTE_TYPE`,
  `WHISPER_LANGUAGE`. New backends: add a class in `app/transcriber.py`.
- **Retention**: `24h` (default) / `7d` / `30d` / `never`, counted from upload; audio is only removed once
  processing is finished. Transcript + metadata are kept forever (`audio_deleted_at` is recorded).
- **Stored per recording**: file_id, key, original name, content type, size, sha256, client IP, user agent,
  received_at, status, attempts, error, transcript, segments, language, audio duration, model used,
  transcribed_at, processing time.

Data lives in `DATA_DIR` (`app.db`, `audio/`). Tests: `.venv/bin/pytest`.
