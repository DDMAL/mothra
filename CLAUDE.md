# Mothra — Claude Code Guide

## What this project is

YOLO-based Optical Music Recognition (OMR) for medieval manuscripts, developed at DDMAL (McGill). It challenges the existing Rodan pipeline by replacing multi-stage pixel-level analysis with end-to-end YOLO object detection.

Distinct parts live in this repo:
- **`landing-page/`** — The primary active web application (React + FastAPI)
- **`staff-finding/`** — Staffline detection (component filtering, centerline fitting, stave grouping); packaged as a local pip distribution and consumed by `landing-page/`'s predict pipeline — see **Staffline detection** below
- **`pitch-finding/`** — Git submodule (`DDMAL/Standalone-Pitch-Finder`); its algorithm #1 supplies the real pitch for MEI encoding, consumed by `landing-page/`'s encode pipeline — see **Pitch finding** below
- **`configs/`, `data/`, `OLD-annotator/`** — ML pipeline experiments and legacy tooling (less active)

---

## Landing page architecture

### Frontend
- **React 19** + **TypeScript** + **Vite** (port 5173 in dev)
- **Tailwind CSS v4** via `@tailwindcss/vite` — no CSS modules, no inline styles
- **No React Router** — navigation is a `view` string switched in `AppRouter.tsx`
- **pdf.js** (`pdfjs-dist`) for PDF → PNG page conversion on upload

Theme colours: `#1D3335` (dark teal, primary bg/text), `#4AADAA` (accent), `#C8E6E3` (light teal)

### Backend
- **FastAPI** + **uvicorn** (port 8001)
- **PostgreSQL** via `psycopg2` — hosted on [Neon](https://neon.tech), connection string in `.env`
- **bcrypt** for password hashing, **python-jose** for JWT (HS256, 72h access token expiry)
- **Refresh tokens**: a separate, longer-lived (30-day) opaque token, hashed (SHA-256) and stored
  in the `refresh_tokens` table, issued alongside the access token at login/register. `POST
  /api/auth/refresh` (sent via `X-Refresh-Token` header, not `Authorization`) verifies it against
  the table and mints a new access token + a new refresh token, revoking the old one (rotation on
  every use). `POST /api/auth/logout` revokes the current refresh token. This replaces the old
  `/api/auth/refresh`, which depended on `get_current_user` and so could never actually help once
  the access token had expired — the exact case it existed to handle.
- Vite proxies `/api`, `/neon`, `/Neon-gh` → `localhost:8001` in dev

### Database schema (auto-created on startup in `auth_api.py:init_db`)
| Table | Purpose |
|---|---|
| `users` | id, username, email, first/last name, password_hash |
| `projects` | id, user_id, name, steps_unlocked, used_image_names, used_model_names, deleted_at, last_opened_at, is_pinned |
| `project_images` | stores image bytes as `BYTEA` |
| `project_models` | model name references only (no file stored) |
| `mei_files` | xml_content as TEXT, corrected flag, `created_at` (used to pick each image's latest MEI revision for the cantus-bundle export); an encode job's rows are written by the task itself (`mei_store.py`), see **Job queue** |
| `ic_xml_files` | the GameraXML a page was encoded from (`xml_content` BYTEA — stored verbatim, since the step-3 XML-upload path accepts non-UTF-8 documents; only the JSON viewer endpoint decodes, `glyph_count`) — one current row per page, written by the encode task (`ic_xml_store.py`), delete-then-insert on re-encode; surfaced as "Generated files → Classifier XML", see **Workflow pipeline** step 2 |
| `activity_log`, `project_logs` | audit trail per project |
| `annotations` | YOLO detections per image (`yolo_txt`), written by the predict job |
| `text_alignments` | text-finding output per image, written by the predict job |
| `staffline_detections` | per-image JSOMR staffline detections (`jsomr_json`), written by the predict job — accumulate-forever, unlike `annotations`'s delete-then-insert; see **Staffline detection** below |
| `jobs` | one row per predict/encode-upload/encode-batch/text-batch job; `status` ∈ `pending/running/succeeded/failed/cancelled`; `params JSONB` stores the exact kickoff kwargs (needed for retry), `retry_of`/`attempt` track retry lineage — see **Job queue** below |
| `job_events` | ordered progress-event log per job (`job_id`, `payload JSONB`) — what `GET /api/jobs/{id}/stream` polls |
| `job_uploads` | raw XML/image bytes staged for a Celery task to pick up, keyed by a short-lived `upload_id` |
| `job_sessions` | encode-job output (`mei_bytes`, `stem`, `manifest`) — replaces the old in-memory `_sessions` dict + `MANIFEST_DIR` tempfiles |
| `refresh_tokens` | `user_id`, `token_hash` (SHA-256 of the raw token), `expires_at`, `revoked_at` — backs the real JWT refresh flow, see **Backend** above |
| `neon_manifests` | `session_id`, `manifest JSONB`, `project_id` (provenance only, not an ownership boundary) — Neon-editor manifests (mothra#230), replaces `NEON_MANIFESTS_DIR/{session_id}.jsonld` files; served back by a dynamic `GET /neon/samples/manifests/{id}.jsonld` route at the same URL shape the old `StaticFiles` mount used |

Schema is migrated forward via `_migrate_db()` in `auth_api.py`. New columns go in the
`_ADDED_COLUMNS` list — `(table, column, definition)` tuples replayed as
`ALTER TABLE ... ADD COLUMN IF NOT EXISTS` on a single pooled connection, with a
`DuplicateColumn` catch kept only as a race safety net (`IF NOT EXISTS` isn't atomic across
concurrent sessions, and backend + worker migrate independently at import).

**`IF NOT EXISTS` is load-bearing, not cosmetic.** These were once bare `ADD COLUMN`s using
`except DuplicateColumn` as control flow. Postgres logs a server-side `ERROR` for a failed
statement *before* the client's exception handler ever sees it, so every pod start wrote ~26
false `ERROR`s into the database log — ~1,900 accumulated lines in production, enough that a
real error would have gone unnoticed. Anything added here must be idempotent *without raising*.

That has a sharp edge for any migration that **backfills data**: `mei_files.created_at`'s
`ADD COLUMN` used to raise on every run after the first, and that raise — aborting the
transaction — was the only thing stopping its backfill from re-running. It now carries an
explicit `created_at IS NULL` guard. A backfill added without such a guard will silently
re-run on every backend and worker start and overwrite live data.

---

## Running locally

**Six processes run together** — the frontend, its backend, the Interactive Classifier service (the IC step iframes it), the text-finding service, the staffline/background layer-separation service, and a Celery worker (predict/encode jobs). Redis must also be running as the Celery broker:

| Port | Process | Role |
|---|---|---|
| `5173` | Vite dev server (landing-page) | Open this in the browser; proxies `/api`, `/neon`, `/Neon-gh` → `:8001` |
| `8001` | landing-page FastAPI (`uvicorn`) | `/api/*`; also reaches IC/text-service/paco-classifier-service server-to-server |
| `8000` | IC service (`ic/` submodule) | IC REST API **and** the built IC SPA (served single-origin) |
| `8002` | text-finding service (`text-service/`) | wraps the `mothra-text` pipeline; called from `:8001` |
| `8003` | staffline classifier service (`paco-classifier-service/`) | wraps the `paco-classifier/` submodule's TensorFlow layer-separation model; called from `:8001`'s worker — see **Staffline detection** below |
| — | Celery worker | runs `/predict`, `/encode-upload`, `/encode-batch`, `/text-batch/run` jobs; no port of its own |

Redis (default `redis://localhost:6379/0`, override via `CELERY_BROKER_URL`) is
**only the Celery task broker** — it holds no application state. All job
status/progress/results live in Postgres (`jobs`/`job_events`/`job_uploads`/`job_sessions`,
see schema above), so restarting Redis doesn't lose any job history.

### One command (recommended)

```bash
./dev.sh          # starts all six; Ctrl-C tears all six down cleanly
./dev.sh -b       # rebuild the IC frontend bundle first (do this after the
                  #   ic/ submodule's frontend changes — else the iframe
                  #   serves a stale build)
./dev.sh -f       # free the ports first if something is stuck on them
./dev.sh -h       # help
```

Ports are overridable (`WEB_PORT=3000 ./dev.sh`). The script assumes the venvs
already exist (`ic/api/.venv`, `landing-page/scripts/.venv`, `text-service/.venv`,
`paco-classifier-service/.venv`) and `landing-page/node_modules` is installed —
it runs them, it doesn't create them. It also soft-warns (doesn't block) if
Redis isn't reachable at `CELERY_BROKER_URL`.

**Every Python venv is Python 3.12** (the version every image runs; `ic/` manages its
own via `uv`). The backend's and text-service's setup steps are in
`landing-page/README.md`; `dev.sh` prints each one when a venv is missing. All three
services' `requirements.txt` files are **locks**, not hand-edited lists — see
**Python dependencies** below — so they are installed with `--no-deps`:
```bash
cd paco-classifier-service && python3.12 -m venv .venv \
  && source .venv/bin/activate && pip install --no-deps -r requirements.txt
```

`paco-classifier-service` runs **TensorFlow 2.22, i.e. Keras 3**, on the
`models_v4/*.h5` weights that Keras 2.5 saved. They load through Keras 3's legacy-H5
path and produce **byte-identical** layers to the old TF 2.15.1 / Keras 2 service
(all six PNGs on the three reference pages, compared by hash). Two things in
`main.py` make that work, and both reach into the submodule from outside it, by
rebinding `recognition_engine.load_model` at import (`load_model_cached` looks the
name up in module globals at call time, so its memoization is kept):

- **`compile=False`.** The files' `training_config` names Adam's `decay`, which Keras
  3 removed. They do still load with the default `compile=True`, but only after
  warnings and an optimizer this service never uses.
- **Model calls are capped at 2 patches (`_ChunkedModel`, `PACO_MAX_PATCHES_PER_CALL`).**
  Keras 3 holds ~190 MB per 256×256 patch during a forward pass, against ~60 MB under
  Keras 2, so the engine's whole-row batches (11 patches on a 1600px-wide page) took
  McGill_MS234-064 to **3.1 GiB, over the pod's 3Gi limit**. Two patches per call
  brought the peak back to the Keras-2 level. Splitting a batch can't change the
  output (the models have no BatchNorm; verified byte-identical), only memory and
  speed. On staging's CPUs it costs some speed: per patch, 2 per call is ~175ms, 4 is
  ~165ms, while TF 2.15's whole rows were ~154ms — so TF 2.22 paco is **~15% slower
  per page** there (McGill: 54s vs 47s), against parity on a laptop. Raise the env
  var in the manifest to trade memory back for speed (4 ≈ +450 MB peak).

Its Keras-3 log noise is expected and harmless: a Masking-layer warning per model
(the layer is a no-op, since inputs are in [0, 1] and its `mask_value` is -1), an
input-structure name warning per model, and a `cuInit` error (no GPU on the node).

### Python dependencies (lock files)

`landing-page/scripts`, `text-service` and `paco-classifier-service` each keep their
**top-level** dependencies, with the reasons for every pin, in `requirements.in`;
`requirements.txt` is the full lock generated from it. To change a dependency, edit
`requirements.in` and re-lock from the repo root (needs `uv`):
```bash
./lock-requirements.sh                     # all three
./lock-requirements.sh text-service        # one
```
It locks `--universal --python-version 3.12`. **torch is never in a lock**: which
build to install is per platform (CUDA 12.6 in the backend image, CPU-only in
text-service, PyPI's default on a Mac), so `requirements.in` pins torch/torchvision
for resolution and the script leaves them (and the CUDA runtime wheels they pull)
out. Install torch first, then `pip install --no-deps -r requirements.txt`; the
Dockerfiles do exactly that and end with `pip check`. Before this, the backend and
text-service installed loose `>=`/unpinned lists that resolved whatever was newest at
build time, so two builds of the same commit could differ — that is how text-service
once shipped ~3 GB of CUDA libraries it never used.

Current pins worth knowing, each explained in its `requirements.in`:

- **Backend torch 2.14.1 on `cu126`**: torch 2.15 is only published for CUDA 13.2;
  the GPU node's driver runs cu126. Bumping torch means re-checking that index first.
- **text-service torch 2.14.0 (CPU)**, not 2.14.1: kraken 7.x declares `torch<=2.14`.
- **kraken 7.2, not 7.3**: on the reference pages 7.3 dropped a line of real text
  from GentAnt1475 (and read one Breviarium word better). Re-test on more pages before
  bumping. kraken 8 will remove the `blla.segment`/`rpred` API `mothra-text` uses.
- **`h5py<3.15`**: TF 2.22's own cap.
- **YOLO `max_det` is passed explicitly** (`yolo_inference.py`'s `MAX_DETECTIONS`,
  1000): ultralytics raised its default from 300 to 1000 between patch releases, and
  under 300 a dense page was silently truncated (GentAnt1475: 300 boxes vs 559).

**In both torch-installing Dockerfiles (backend, text-service) torch goes in before
`COPY requirements.txt`.** A lock edit then re-versions only the small layer after
it, not the ~3.8 GB torch layer — which every node has to re-pull, and a cold pull
can outlast the deploy's migration wait (11m41s on k3s-node-5 on 2026-12-21 against
what was then a 600s wait; it is 1200s now, and re-running the failed deploy job warms
one more node each time).

### Manual (one terminal each)

```bash
# Terminal 1 — IC service (:8000)
cd ic/api && HOST=127.0.0.1 PORT=8000 .venv/bin/ic-api

# Terminal 2 — text-finding service (:8002)
cd text-service && .venv/bin/uvicorn main:app --port 8002

# Terminal 3 — staffline classifier service (:8003)
cd paco-classifier-service && .venv/bin/uvicorn main:app --port 8003

# Terminal 4 — landing-page backend (:8001)
cd landing-page/scripts && source .venv/bin/activate
uvicorn main:app --reload --port 8001

# Terminal 5 — Celery worker (predict/encode jobs; -B runs the embedded
# beat scheduler for periodic job_uploads/job_sessions cleanup, see
# celery_app.py's beat_schedule)
cd landing-page/scripts && source .venv/bin/activate
celery -A celery_app.celery_app worker -B --loglevel=info --pool=threads --concurrency=2

# Terminal 6 — landing-page frontend (:5173)
cd landing-page && npm run dev
```

Open `http://localhost:5173`. All `/api/*` calls proxy to the backend automatically.

**Environment** — `landing-page/scripts/.env` (secrets only; non-secret paths/URLs
live in `landing-page/scripts/config.yaml`, see **Configuration** below):
```
DATABASE_URL=postgresql://...   # Neon connection string
MOTHRA_SECRET=...               # JWT signing key
```
Optional env var overrides (all have working `config.yaml` defaults):
`IC_API_URL`, `IC_PUBLIC_URL`, `TEXT_API_URL`, `PACO_API_URL`, `CELERY_BROKER_URL`.

### Configuration (`config.py` / `config.yaml`)

`landing-page/scripts/config.yaml` centralizes non-secret paths (`MODELS_DIR`,
`MOCK_DATA_DIR`, `MEDIEVAL_MODELS_DIR`) and service URLs
(`IC_API_URL`, `IC_PUBLIC_URL`, `TEXT_API_URL`, Celery's `broker_url`) that used
to be scattered as inline `Path(__file__).parent / "..."` literals or
`os.environ.get(..., "http://localhost:PORT")` defaults across several files.
`config.py` loads the YAML and lets any matching env var override it — this is
what makes it possible to re-point services at container hostnames in Docker
(see **Deployment** below) without editing source. `DATABASE_URL`/`MOTHRA_SECRET`
are deliberately **not** in `config.yaml` — they're secrets and stay in `.env`/environment only.
The same split applies to Cantus Ultimus: `CU_API_URL` is a `config.yaml` service URL,
while `CU_DEPOSIT_TOKEN` is a secret and lives only in `.env`/the environment. Unlike
`MOTHRA_SECRET` the token is **not** required at import — a deployment that never submits
to CU is valid, so `cu_api.py` reports "not configured" at call time instead of
CrashLoopBackOff-ing the backend.

Note `_url()` treats an **empty** env var as unset, not as an override. This matters
because `docker-compose.yml` passes optional settings as `VAR: ${VAR:-}`, which hands the
container an empty string rather than omitting the variable — a bare `os.environ.get`
would take that as a real override and produce requests against no host at all.

### Job queue (Celery + Postgres)

`POST /api/projects/{id}/predict`, `POST /api/encode-upload`,
`POST /api/encode-batch`, and `POST /api/projects/{id}/text-batch/run` no
longer stream results directly — each returns `{"job_id": ...}` immediately
after enqueuing a Celery task (`tasks_predict.py` / `tasks_encode.py` /
`tasks_text_batch.py`), and the frontend connects separately to
`GET /api/jobs/{job_id}/stream` to watch progress. That endpoint
(`jobs_api.py`) polls the `job_events` table and re-emits the same
`data: {...}\n\n` SSE frames the old in-request generator used to `yield` —
`ProcessingPage.tsx` didn't need to change at all, only the two-step
kickoff-then-stream wiring in `AppRouter.tsx` (via `apiFetchJobStream()` in
`lib/apiFetch.ts`, which also reports the kickoff's `job_id` back via an
`onJobId` callback so the frontend can cancel/retry it later). Redis is purely
the Celery broker; Postgres (`jobs`/`job_events`) is the single source of
truth for job status, so there's no Celery result backend configured.
`job_uploads`/`job_sessions` get an hourly periodic sweep via the worker's
embedded Celery beat scheduler (`celery_app.py`'s `beat_schedule`,
`tasks_cleanup.py`'s `cleanup.run_periodic` task calling
`job_store.run_periodic_cleanup()`) plus an immediate one at backend startup
(`main.py`) — previously this only ran once at backend startup, so a
long-lived pod never got swept again (see the retry note below — this got
slightly more important, not less). Known gap: a dead worker is still
detected via a ~90s staleness timeout rather than immediately.

**An encode job saves its own MEI; the stream only reports it.** `_encode_one`
(`tasks_encode.py`) files each page's `mei_files` row through
`mei_store.store_encoded_mei()` right after `session_put`, together with the
`project_logs` "encoding" entry and the `mei_produced` activity row, and puts the
new row's `mei_id` in the `result` event. Until then only the *browser* saved it:
`useEncodingFlow.ts` POSTed `/api/projects/{id}/mei` from that `result` event, so a
stream that never reached the page — what happened on the first production run
after the Python 3.12 upgrade, while the backend's event loop was blocked (see
**Backend patterns**) — left a `succeeded` job with no MEI in the project, and
`retry` refuses a job that succeeded. The frontend now uses `ev.mei_id` when it is
there and POSTs only when it isn't (a worker from before this change, or a write
that failed — `store_encoded_mei` never raises, it returns `None` and the frontend
falls back), so a mixed rollout neither drops nor doubles a page. The stored log
is the same text the browser used to send: the item's own "log" lines, prefixed
`[item+1/total] ` in a batch. A resumed job's replayed `result` event no longer
re-POSTs a second revision either. `add_mei` writes through the same
`mei_store.insert_mei_row()`, and treats a POST whose XML is byte-identical to the
page's latest revision as a no-op that answers with the existing id
(`mei_store.latest_identical_mei()`). That is what keeps a frontend from before this
change — which POSTs every MEI the task already filed — from doubling each page; the
first staging deploy did exactly that, because the browser had cached `index.html`
heuristically and loaded the previous build. `main.py`'s `serve_spa` now sends
`index.html` with `Cache-Control: no-cache` (the hashed `/assets` stay cacheable), so a
deploy reaches the next page load; the idempotent `add_mei` covers tabs left open
across one.

**Job cancellation** (`POST /api/jobs/{id}/cancel`, `jobs_api.py`) calls
`celery_app.control.revoke(job_id, terminate=True)` **and** flips a
cooperative flag other tasks check between iterations
(`job_store.check_cancelled()`, raises `JobCancelled`). Both matter: because
the worker runs `--pool=threads` (see below), `terminate=True` cannot actually
kill an in-flight task — there's no child OS process to signal, only a
thread. `revoke()` alone only stops a task that hasn't started yet (workers
check a broadcast revoked-id set before picking one up). For a task already
running, the cooperative check inside `tasks_predict.py`'s and
`tasks_text_batch.py`'s per-image loops (and `tasks_encode.py`'s per-item
batch loop) is what actually stops it. If you add a new long-running task,
it needs its own `check_cancelled()` call in its loop or cancellation will
silently no-op for it once it's running.

**Job retry** (`POST /api/jobs/{id}/retry`) replays a `failed` job's exact
original kickoff kwargs (persisted in `jobs.params` at kickoff time) as a new
job, linked via `jobs.retry_of`/`jobs.attempt`. This is deliberately separate
from `ProcessingPage.tsx`'s older `retryKey`-based "restart" button, which
just re-invokes `streamRequest` client-side with freshly-collected params —
"retry" (server-tracked, same params) and "restart" (client-side, re-collects
params) now coexist as distinct buttons. For `encode_upload`/`encode_batch`
retry to work at all, `tasks_encode.py` had to stop dropping staged
`job_uploads` rows in a blanket `finally` — they're now only dropped on the
success path, so a failed job's XML/image bytes survive long enough to be
retried. Those rows no longer leak indefinitely: the hourly periodic sweep
described above (`job_store.run_periodic_cleanup()`) now catches
`job_uploads` left behind by jobs that fail and are never retried, so the
worst case is about a day of retention rather than forever.

**The worker must run with `--pool=threads`, not Celery's default `prefork`.**
`prefork` works by `fork()`-ing a child process per worker slot; PyTorch (and
other native BLAS/OpenMP-using libraries pulled in by `ultralytics`) is not
fork-safe, and a `predict.run` task will segfault the forked child almost
immediately (`WorkerLostError: Worker exited prematurely: signal 11 (SIGSEGV)`)
the instant it touches a loaded YOLO model — confirmed by actually running a
predict job locally, not just by inspection. `--pool=threads` runs tasks in
threads within one process instead, avoiding the fork entirely; concurrency is
still real since PyTorch/numpy release the GIL during actual tensor ops.

### Staffline detection

`tasks_predict.py`'s per-image loop runs a staffline-detection stage right
after YOLO produces stave-class ("staves", merged slot 2) boxes for that
image: connected-component filtering → Huber-robust centerline fit →
duplicate/fragment reconciliation → stave grouping, via
`landing-page/scripts/staffline_stage.py`. This wraps the `staff-finding/`
module — a separate, actively-developed staffline-detection codebase in this
repo (see `staff-finding/dox/STATUS.md` for its own design notes and ADRs) —
packaged as a local pip distribution (`staff-finding/pyproject.toml`,
installed via `pip install -e staff-finding/`; only the six algorithmic
modules are packaged, not its CLI drivers).

Results are stored per-image in `staffline_detections` (schema above) as a
JSOMR-shaped JSON array — one record per detected line, with its bounding
box, fitted centerline, and stave assignment. `tasks_encode.py`'s
`_resolve_hints()` now resolves stave positions through a 3-tier fallback:
`staffline_detections` (via `staffline_adapter.py`'s `staves_from_jsomr()`,
richer per-line curve fits) → `annotations.yolo_txt` (`parse_yolo_stave_hints()`,
the older geometry-only heuristic) → glyph-position clustering
(`estimate_staves_from_glyphs()`). Any project/image without a
`staffline_detections` row (predates this feature, or detection failed/found
nothing) falls through unchanged to the pre-existing behavior.

**Medieval preset only:** before the stave `.pt` model runs, the page image
is also sent to `paco-classifier-service` (`landing-page/scripts/paco_api.py`'s
`classify_stafflines()`, a plain-`urllib` HTTP bridge — see **Running
locally** above for why this is its own service rather than an in-process
import), which wraps the `paco-classifier/` submodule
(`DDMAL/Paco_classifier`, branch `main`) — a
TensorFlow auto-encoder that splits the page into a background-only layer
and a stafflines-only layer (both transparent PNGs). The weights,
`paco-classifier/models_v4/{model_0.h5,model_1.h5}` (`model_0`=background,
`model_1`=stafflines), live **inside the submodule itself** — checked into
`DDMAL/Paco_classifier`, not bundled/Git-LFS-tracked separately in this
repo, unlike the medieval `.pt` checkpoints. Bumping to a retrained pair is
therefore a `git submodule update --remote` (or re-pointing the submodule
at a new commit), not a file swap in this repo; `main.py`'s
`_resolve_staffline_models_dir()` also honors a `STAFFLINE_MODELS_DIR` env
override for pointing at an unreleased pair without touching the submodule
pin at all. The stave model then runs on the **stafflines-only layer**, not
the raw page, so `staffline_stage.py`'s component-filtering/centerline-fitting
crops from that cleaner signal instead of raw parchment texture.
Implemented in `tasks_predict.py`'s `_run_medieval_inference()`: the
classifier-then-stave-model pass runs in a background `threading.Thread`
concurrent with the main thread's text/music YOLO pass (the classifier's
TF inference is the slow half of a predict request) — deliberately kept off
the task's own shared `cur`/`con` connection, since nothing about this
pattern has ever needed cross-thread DB access before. If
`paco-classifier-service` is unreachable or errors, it falls back to
running the stave model on the raw page image (today's pre-existing
behavior) rather than failing the job. **Known accepted gap:** an image
whose annotation row was first written by `tasks_text_batch.py` (unaffected
by this — it still calls `YoloModelSet.infer()` on the raw page) stays on
raw-page stave boxes permanently under `tasks_predict.py`'s
`has_annotation`-reuse skip, unless that row is deleted and predict is
re-run — same class of staleness already accepted for `job_uploads`/
`job_sessions` (see **Things that don't exist yet** below).

Deliberately deferred for now (each is a caller-controlled parameter or a
swappable stage, not a hardcoded limitation, so enabling any of them later
needs no re-plumbing):
- **Ink-separation ("BGR")** — `staff-finding/scripts/bgr_adapter.py` wraps an
  external, unvendored `muscrat/layer_sep` repo reachable only via hardcoded
  paths on specific developer machines (no tests, no Docker/LFS story yet).
  This is a *different* layer-separation model than `paco-classifier-service`
  above (muscrat/layer_sep vs. Paco_classifier) and remains fully deferred —
  `staffline_stage.py` itself still runs directly on whatever crop it's
  handed (raw page, or now the Paco-classifier's stafflines layer); Sauvola
  binarization (`component_filter.py`'s tuned default) is the interim
  mitigation for faint ink either way.
- **`interpolate_staves.py`** (gap-fill/edge-extrapolation for missing lines)
  stays off (`interpolate_missing=False`) per `staff-finding/dox/STATUS.md`'s
  "not yet validated across the corpus" caveat.
- **`fallback_redetect.py`** (re-probing under-populated staves with a second
  YOLO pass) isn't wired up — it needs an already-loaded stave-detector model
  instance, which custom (non-medieval-preset) models don't have one of.

### Pitch finding

`tasks_encode.py` runs a pitch-finding stage (`landing-page/scripts/pitch_stage.py`)
right before `build_mei()`, wrapping **algorithm #1** of the `pitch-finding/`
submodule (`DDMAL/Standalone-Pitch-Finder`, `scripts/pitch_finder.py`). This
replaces what was a documented placeholder: `encode_to_mei.py` used to read
every `<nc>`'s pname/oct from the glyph bbox's *geometric center* against an
*assumed* clef (`_step_from_y` + `_pitch_from_step`, C-clef on line 3 by
default). What the real algorithm adds:

- the anchor is an **ink centroid of a per-class crop** of the glyph (a virga's
  notehead, not its stem; a podatus's bottom-left head, not the midpoint of
  both), so the measured row belongs to an actual notehead;
- a multi-note neume is **decomposed** from that one anchor plus the
  cheatsheet's interval list, with the anchor bound to whichever note the crop
  isolated — a torculus's three notes are placed off the head that was
  measured;
- the clef is the page's **own detected clef glyph**, resolved per stave and
  per reading position, and its measured staff line is what gets emitted as
  `<clef @line>`.

`pitch_stage.py` hands `build_mei()` two **advisory, glyph-id-keyed** tables
(`pitch_map`, `clef_line_map`) and never changes the MEI's structure: the `<nc>`
count, `@tilt`/`@ligated` attrs, `<liquescent/>` and per-component zone splitting
still come from `assets/mei_encoding/{square,hufnagel}.csv` via `neume_mapping.py`,
which is what Neon corrects against. `encode_to_mei._resolve_pitches()` then picks,
**per glyph**: the supplied per-component pitches → the supplied *first* pitch with
the rest chained by `@intm` (`_chain_from_pitch`, for the classes where the two
component counts disagree: a repeated-note neume resolves to one note, as does an
unknown class) → the old geometric placeholder. So the placeholder is now a
per-glyph fallback rather than the whole pitch story, and still covers
`missing_staff`/`missing_clef`/`no_line_coverage` glyphs, unclassified bboxes, and
any deployment without a `pitch-finding/` checkout.

`neume_shapes.load_neume_shapes()` is deliberately pointed at **mothra's own**
`assets/mei_encoding/*.csv`, not the submodule's `neumes-cheatsheet/` copy, so
the intervals and the emitted `<nc>` list are read from the same file (both
descend from `ic/core/data/train/csv-*_neume_level_newest.csv`; mothra's carries
extra rows and a hufnagel variant).

Staff-line input, in preference order: the `staffline_detections` JSOMR records
`_resolve_hints()` already resolves as its tier-1 stave source (real per-line
curve fits, so a note's step is read against the fitted line *at that note's x*
— `_resolve_hints` now returns those raw records alongside the `StaveBbox` list
`staves_from_jsomr()` flattens them into), else flat lines synthesized from each
`StaveBbox.line_ys`. Either way they go through the submodule's own
`staff_regroup`/`staff_io` loaders, so its two-column regrouping and
fragment-collapsing apply — including for the rows `assign_glyphs_to_staves()`
recovers.

**Emitting the measured `<clef @line>` is load-bearing, not cosmetic.** Verovio
positions an `<nc>` from its pname/oct *against the declared clef line*, so a
clef read off the page at line 1 but declared at line 3 renders that whole
stave's notes two lines from where the ink is — the same class of silent,
page-wide offset `_stave_zone_bounds` documents for zone height vs. line
spacing. `_step_from_y`'s own placeholder reference moves with it for the same
reason, and a mid-stave clef change now also rebinds it (previously left on the
stave default, because nothing measured a changed clef's position).

Verified against the submodule's own recorded runs: `pitch_stage.py` reproduces
`run_pitch_finding.py`'s output **exactly** — 162/162 glyphs on
`McGill_MS234-064`, 133/133 on `Breviarium_ad_usum_crop` (the two-column
regrouping case), 21/21 on `GentAnt1475_0017_AC_rightcrop`, same pitches, same
coverage. On the same pages the clef measurement lands within 0.3 steps of an
exact staff line every time (5.78–6.02 → line 4, −0.27/−0.12 → line 1), and
C-clefs come out exactly two lines above the F-clefs on their own staves.

The stage **never raises**: no submodule checkout, no opencv (the submodule's
`glyph_pixels` imports `cv2` at module level), no usable staff-line geometry, an
undecodable page image, or an error inside the algorithm all come back as an
empty result plus a job-log line naming which one it was — following the
submodule's own "never silently degrade" rule, the log also counts every
`pitchless_symbol`/`missing_staff`/`missing_clef` reason and every
`pixel_anchor_unavailable`/`approximate_unknown_shape`/`shape_from_class_name`/
`sparse_stave_lines`/`clef_after_glyph`/`clef_octave_unconfigured` flag.
`MOTHRA_PITCH_FINDING=0` forces the placeholder back on without a redeploy.

Not pip-installed, unlike `staff-finding/`: that repo carries its own
`pyproject.toml` and this one doesn't (it's a prototype driven by its CLIs, with
flat cross-imports like `import clef_rules`), so `pitch_stage.py` appends its
`scripts/` dir to `sys.path` instead — the same flat-module resolution its own
CLIs rely on. `config.py`'s `PITCH_FINDING_DIR` locates it (`config.yaml`
default `../../pitch-finding/scripts` for a bare-metal checkout; the Dockerfile
sets the env override, since only it knows where the additional build context
landed).

**Known limitations, carried over from the submodule and not fixed here:**
absolute octave numbers ride on `clef_rules.CLEF_OCTAVE_REFERENCE`, an
unvalidated placeholder register (`C=4/F=3/G=4` — the same assumption
`encode_to_mei._CLEF_PITCH_REF` already made); letter names and step distances
from the clef are the trustworthy part. There is still **no human-verified pitch
ground truth** for either of the submodule's two algorithms, so this is a much
better prediction, not a validated transcription — a human still corrects it in
Neon. Algorithm #2 (`rodan_pitch_finder.py`, one pitch per glyph) is
deliberately not wired up; it exists upstream as an independent baseline to
compare against.

### Deployment (Kubernetes, CI/CD via GitHub Actions)

**Merging to `main` deploys production automatically. Staging is deployed on
demand from any branch** — Actions → `ci-cd` → Run workflow → pick the branch →
leave `environment: auto`. Staging is deliberately *not* push-triggered: it's a
single shared environment behind a ~25-minute four-image build, so having ~20
active branches auto-deploy into it would only thrash both.
`.github/workflows/build-images.yml` (job name `ci-cd`) therefore runs on push to
`main` only, plus `workflow_dispatch` from any ref:
1. **build** — builds `backend` (`landing-page/Dockerfile`), `ic` (`ic/Dockerfile`),
   `text-service` (`text-service/Dockerfile`, build context is the repo root
   since it needs the sibling `mothra-text/` submodule), and
   `paco-classifier-service` (`paco-classifier-service/Dockerfile`, likewise
   root-context for the sibling `paco-classifier/` submodule — which carries its
   own `models_v4/*.h5` weights in-tree, so `submodules: recursive` covers them
   with no LFS involved), and pushes each to
   `ghcr.io/ddmal/mothra-{backend,ic,text-service,paco-classifier-service}`, tagged by short SHA
   (`sha-<short>`), by branch, and `latest` **from `main` only** (both environments
   share these image repos, so an ungated `latest` would be whichever one pushed
   last). `worker` reuses the `mothra-backend` image, so it isn't built separately.
   Checkout pulls submodules recursively and Git LFS (the bundled medieval `.pt`
   weights — without `lfs: true` they'd check out as pointer stubs and inference
   would fail at runtime). The backend build passes **two** named build contexts,
   `staff_finding=./staff-finding` and `pitch_finding=./pitch-finding` (a
   newline-separated list) — a missing one is not silent, BuildKit reads the
   `COPY --from=<name>` as an *image* reference and fails trying to pull
   `docker.io/library/<name>:latest`.
2. **resolve** — maps the ref to an environment: `main` → production, any other ref
   → staging. Outputs `dir` (`k8s` or `k8s/staging`) and `suffix` (`""` or
   `-staging`). `workflow_dispatch` takes an `environment` input
   (`auto`/`staging`/`production`, default `auto`) so staging can be redeployed from
   `main`; dispatching `production` from a non-`main` ref is refused.
3. **deploy** (needs `build` + `resolve`) — using the `KUBECONFIG` repo secret, pins
   `$dir/backend.yaml`/`worker.yaml`/`ic.yaml`/`text-service.yaml`/`paco-classifier-service.yaml`/`migrate-job.yaml`
   to this commit's
   `sha-<short>` tag (and now *fails* if that `sed` matched nothing, since `sed`
   exits 0 on no-match and would otherwise ship a stale tag), then **runs the
   migration Job to completion** (deletes any prior same-named Job, applies
   `$dir/migrate-job.yaml`, then polls the Job's conditions for up to 1200s — a
   cold pull of the backend image is what takes the time, and a polled wait, unlike
   `kubectl wait --for=condition=complete`, fails within 10s of a `Failed` Job instead
   of sitting out the whole timeout — dumping its logs and failing the deploy if it
   doesn't complete, with an annotation saying whether the pod was still pulling
   (re-run) or the migration failed — mothra#220 row 31) *before*
   applying `$dir/backend.yaml`/`worker.yaml`/`configmap.yaml`/`ingress.yaml`,
   then `kubectl rollout status` on
   `backend{suffix}`/`worker{suffix}`/`ic{suffix}`/`text-service{suffix}`/`paco-classifier-service{suffix}`.
   redis, postgres, secrets and the PV/PVC are excluded from CD. `concurrency` is keyed on
   the resolved environment, so production and staging deploys don't block each other.
   **Every one of those six manifests must be pinned via `$dir`, never a hardcoded
   `k8s/` path.** `paco-classifier-service.yaml` was briefly both hardcoded to `k8s/`
   *and* missing from the `sed` list: a staging deploy would then have applied
   *production*'s paco Deployment with the unrewritten `sha-0000000` placeholder,
   taking production's classifier to `ImagePullBackOff` — and the fail-loudly guard
   wouldn't have caught it, since it only iterates the `sed` list.

**`text-service` and `paco-classifier-service` roll out with `strategy: Recreate`, and
three timeouts must stay ordered.** Both are `replicas: 1` and memory-heavy, and on
2026-09-25 every schedulable node in this cluster ran at 81-88% memory requests.
The 2026-10-04 right-sizing (`k8s/README.md`'s **Resource sizing**, which also holds the
PromQL to re-measure) cut both requests to 1536Mi,
from 2Gi and 3Gi. That eases the squeeze but doesn't remove it, so Recreate stays. Under the
default RollingUpdate, `maxSurge` 25% rounds **up** to 1 while `maxUnavailable` 25%
rounds **down** to 0 — so a rollout is required to hold the old *and* the new pod's
reservation at once, the new pod has nowhere to land, and it sits in `FailedScheduling
... Insufficient memory` until some unrelated workload frees memory (~8 minutes, on
2026-09-25). `Recreate` drops the old pod first, so the replacement schedules into the
space it just freed. Both services degrade softly during the gap, which is what makes
this safe: `paco_api.py` falls back to raw-page stave detection, and `tasks_predict.py`
logs a text-finding error and finishes the job without that page's alignment.

The deadlines around it must satisfy **startupProbe budget < CI rollout wait <
`progressDeadlineSeconds`**, currently 600s < 900s < 1200s for both. The default
`progressDeadlineSeconds` is 600s — *exactly* `text-service`'s startup budget before the
image pull is even counted — so the Deployment declared the rollout Failed while the pod
was still starting normally, and `kubectl rollout status` reported that failure no matter
how long CI was willing to wait. **Raising the CI timeout cannot fix a progress-deadline
trip**; the deadline belongs to the Deployment. Keeping CI's wait in the middle makes it
the single place a deploy is judged, while a genuinely wedged pod is still caught sooner
by its startupProbe killing the container into CrashLoopBackOff. `paco-classifier-service`'s
budget was 300s until the TF 2.22 / Keras 3 move: its first container on the 2026-12-21
production deploy was killed by the startupProbe after 326s of a cold boot (the warm retry
was Ready in 56s), so it now gets text-service's 600s.

**`ic` obeys the same ordering, against a shorter CI wait.** It had no `startupProbe` at
all until 2026-09-28, so its `livenessProbe` (20s delay + 3 failures 15s apart) killed it
for "not up yet" at ~65s — observed on the production deploy of `0ebc8d3`, where the pod
was SIGTERMed at exactly 60s with `connection refused` on 8000 and survived only because
the retry booted warm in ~25s. Its budget is **150s (30 x 5s)**, and the ceiling is real:
CI waits `--timeout=300s` on `ic` rather than the 900s the other services get (it is
rolled out and waited on *before* `backend`, so a compatible IC exists when the backend's
`verify_ic_finalize_support()` runs), giving **150s < 300s < 600s**. Raising `ic`'s budget
past 300s hands the failure straight back to CI. Its `startupProbe` uses `httpGet
/healthz` while its readiness/liveness probes are still bare `tcpSocket`: IC's `healthz()`
returns `status: "ok"` even when the database is unreachable, deliberately, so probing it
on a schedule cannot turn a DB hiccup into a restart loop.

A dispatched run executes the **selected branch's** copy of the workflow and of
`k8s/staging/`, not `main`'s. That's what makes it possible to test manifest edits
on the branch that makes them, but it also means a branch cut before the staging
commit (`654f18e`) still carries the pre-staging workflow — no `resolve` job, so it
would deploy the *production* manifests. Merge `main` into a branch before
dispatching it.

**Two environments share the `mothra` namespace**, separated only by naming:
production manifests are in `k8s/`, staging's are in `k8s/staging/` with *identical
filenames*, and every staging object suffixes `-staging` onto its `metadata.name`,
`app` label **and selectors** (see `k8s/README.md`). Dropping that suffix from an
`app` label makes production's Service select a staging pod; leaving a staging
manifest pointing at `mothra-secrets`/`mothra-config` makes staging boot green
against the production database and `_migrate_db()` ALTER production's tables — both
fail silently, so treat the suffix as the invariant when editing these files.
Committed staging manifests carry the placeholder image tag `sha-0000000`, which is
deliberately not a real tag so a missed rewrite fails loudly.

**Postgres is not part of this repo's deploy** — each environment has its own
deployment in the `postgres` namespace, reached cross-namespace via `DATABASE_URL`
(`mothra-postgres.postgres.svc.cluster.local:5432` for production,
`mothra-staging-postgres.postgres.svc.cluster.local:5432` for staging; **same
database name `mothra`, only the host differs**) — so a Mothra deploy never touches
the database deployment. Ingress is Traefik: `mothra.simssa.ca` → backend and
`mothra-ic.simssa.ca` → ic for production, `mothra.staging.simssa.ca` /
`mothra-ic.staging.simssa.ca` for staging, each with a `Middleware` in its
`ingress.yaml` adding a `frame-ancestors` CSP on the IC host so the campus proxy's
blanket `X-Frame-Options: SAMEORIGIN` doesn't block the IC iframe. Staging also runs
its own `redis-staging` broker — a shared broker would let the two environments'
Celery workers steal each other's tasks off the default `celery` queue, and the
worker's `celery inspect ping` probes would still pass while that happened.
For the same reason staging runs its own `paco-classifier-service-staging`, with
`mothra-config-staging` setting `PACO_API_URL` to that Service by its suffixed name:
inside the shared namespace the bare name `paco-classifier-service` resolves to
*production*'s classifier, and omitting the key entirely is no safer — `config.py`
would fall back to `config.yaml`'s `http://localhost:8003`, nothing would answer,
and `paco_api.py`'s graceful raw-page fallback would silently leave staging running
a different staffline pipeline than production.

**`CU_API_URL` is the same trap, one namespace over, and it fails more quietly.**
Cantus Ultimus lives in its own `cantus-ultimus` namespace and splits *its*
staging from *its* production by exactly the same `-staging` name suffix
Mothra uses inside `mothra` — so `mothra-config` points at
`http://app.cantus-ultimus.svc.cluster.local:8001` and `mothra-config-staging`
**must** point at `http://app-staging.cantus-ultimus.svc.cluster.local:8001`.
Getting it wrong files staging's throwaway test submissions into the review
queue real CU admins work through, and nothing errors — the deposit genuinely
succeeds, it is simply filed in the wrong place. Each environment also needs the
deposit token issued by **its own** CU (`CU_DEPOSIT_TOKEN` in its own Secret); a
shared token would let staging write into production CU regardless of the URL.

**That URL names CU's Django Service (`app`), deliberately NOT its nginx.** Do
not "fix" it to `nginx`/`nginx-staging:8000`, which looks like the obvious
choice and is the one that fails. CU's `nginx.conf` ends with

```nginx
server { listen 8000 default_server; return 444; }   # host-spoofing guard
server { listen 8000; server_name cantus.simssa.ca cantus.staging.simssa.ca
                                  dev-cantus.simssa.ca localhost nginx; ... }
```

and a cross-namespace caller can only address a Service by its full
`svc.cluster.local` name, which matches none of those (bare `nginx` is on the
list, but a bare name resolves inside `mothra`, where no such Service exists).
Every request therefore hits `return 444` — the connection is closed with **no
response at all**, so urllib raises `RemoteDisconnected` rather than reporting
an HTTP status, and it reads like a network fault rather than a rejection.
Nothing is lost by skipping nginx: it terminates TLS and serves static files and
IIIF, none of which a server-to-server JSON call touches.

**This depends on a setting in the *other* repo.** Django only accepts that FQDN
because CU's own `EXTRA_ALLOWED_HOSTS` lists it
(`k8s/cantus-ultimus{,-staging}/app/configmap.yaml` in DDMAL/cantus); drop the
entry and every deposit becomes a `400` from Django's `ALLOWED_HOSTS` check.
**As of 2026-09-22 only staging has it live** — DDMAL/cantus carries the FQDN for
both environments in-repo, but the running production `app-config` is still
`app,cantus.simssa.ca`, so production deposits will `400` until that ConfigMap is
applied and `app` restarted.

Omitting `CU_API_URL` entirely falls back to `config.yaml`'s
`https://cantus.simssa.ca`, i.e. production. In-cluster that currently answers
`403` (the campus proxy refuses pod traffic), so it fails loudly there rather
than quietly depositing into production — but from a bare-metal checkout, which
reaches the public host normally, it would not.
`stored_models` (locally-uploaded custom YOLO checkpoints, written by
`models_api.py`) is **not baked into the image** — it's a static NFS
PersistentVolume (RWX, `stored-models-pv.yaml`/`-pvc.yaml`) mounted on both
`backend` and `worker` so uploads persist across rollouts and are visible to
whichever service reads them; each environment gets its own PV on its own NFS path
(`/srv/nfs/mothra/…` vs `/srv/nfs/mothra-staging/…`), since a shared one would let a
staging delete destroy a production checkpoint.

**Manual apply** (redis/postgres/secrets/PV excluded from CD; apply by hand when needed):
```
kubectl apply -f k8s/secret.yaml -f k8s/configmap.yaml
kubectl apply -f k8s/stored-models-pv.yaml -f k8s/stored-models-pvc.yaml
kubectl apply -f k8s/redis.yaml
kubectl -n mothra delete job/migrate --ignore-not-found && kubectl apply -f k8s/migrate-job.yaml \
  && kubectl -n mothra wait --for=condition=complete job/migrate --timeout=120s
kubectl apply -f k8s/ic.yaml -f k8s/text-service.yaml -f k8s/paco-classifier-service.yaml -f k8s/backend.yaml -f k8s/worker.yaml
kubectl apply -f k8s/ingress.yaml
```
The migration Job (`k8s/migrate-job.yaml`, mothra#220 row 31) must complete before
backend/worker are applied -- `init_db()`/`_migrate_db()` no longer run as an
import-time side effect of `auth_api.py`, so backend/worker now fail loudly on
missing tables instead of silently creating the schema themselves.
Same commands with `k8s/staging/` for staging. `kubectl apply -f k8s/` does not
recurse into `k8s/staging/` (that needs `-R`), so the two can't be mixed up by a
directory-wide apply. Staging's one-time prerequisites (its Postgres deployment, the
NFS export, DNS/proxy vhosts, its Secret, and the first-boot ordering) are in
`k8s/README.md` — none of them are created by this repo.

**Known follow-ups** (from `k8s/README.md`): `text-service`'s `/batch-download/{id}` uses local disk keyed by
`batch_id`, so it needs shared storage (or a single replica) if batch
downloads are used at scale. Both `worker` Deployments are pinned to
`k3s-gpu-node-1` and share one MIG instance with no scheduler arbitration, so
concurrent inference in both environments can raise `torch.OutOfMemoryError` in
either one (not visible as `OOMKilled` — the memory limit covers host RAM, not VRAM).

The old `render.yaml` Render Blueprint (single-service, no worker, no Redis)
is retired — it predated the job queue and would never have processed
predict/encode jobs correctly. If a Render service was ever created from it,
that needs to be deleted/disconnected on Render's side too — removing the
file doesn't un-hook an existing deploy.

### Local/manual container runs (`docker-compose.yml`)

A `docker-compose.yml` at the repo root mirrors the same stack (redis + ic +
text-service + paco-classifier-service + backend + Celery worker) for local
testing without a cluster — the k8s manifests were modeled on it, not the
other way around. `worker` reuses the `backend` image, just overrides the
`command:`. Before building: `git submodule update --init --recursive`
(brings in `paco-classifier/models_v4/`'s weights along with the rest of
that submodule — no LFS involved) and `git lfs pull` (see above — same LFS
caveat applies locally for the medieval `.pt` weights specifically:
`git-lfs` must be installed and registered, `brew install git-lfs && git
lfs install`, *before* pulling, or those files silently stay as pointer
text). `POSTGRES_PASSWORD`/`MOTHRA_SECRET` come from a root-level `.env`
(gitignored, separate from `landing-page/scripts/.env`) that Compose
auto-loads; both are required (`${VAR:?...}`), so `docker compose up`
fails at interpolation rather than booting the bundled Postgres on a
guessable password. `DATABASE_URL` stays optional and defaults to that
bundled service using `POSTGRES_PASSWORD` — set it only to point at an
external/managed database. Postgres reads `POSTGRES_PASSWORD` at initdb
only, so changing it later needs the `pgdata` volume recreated
(`docker compose down -v`).

The `pitch-finding/` submodule rides in the same way, as a second additional
build context (`pitch_finding`) on the same three services — but only its
`scripts/` dir is copied (the repo also carries ~70MB of sample page images and
debug renders nothing at runtime reads), it is *not* `pip install`-ed, and the
Dockerfile sets `PITCH_FINDING_DIR` so `config.py` can find where it landed.
See **Pitch finding** above for why it's a sys.path directory rather than a
package.

`staff-finding/` (a sibling directory of `landing-page/`, holding the
staffline-detection module `staffline_stage.py` imports — see **Staffline
detection** above) sits outside `landing-page/`'s own Docker build context.
`docker-compose.yml`'s `backend`/`worker`/`migrate` services and
`.github/workflows/build-images.yml`'s backend image build both pass it in as
a named BuildKit "additional build context" (`staff_finding`), which
`landing-page/Dockerfile` then `COPY --from=staff_finding`s into the image
before `pip install`-ing it (non-editable — the source tree is already
baked into the image via that `COPY` regardless, so `-e` would only add an
unused editable-install pointer back at itself; `staff-finding/.dockerignore`
keeps its large test-fixture/experiment directories out of what actually
gets sent to the Docker daemon). Skipping this wiring doesn't silently ship a
broken image — it fails the build itself: `docker compose build`'s
`backend`/`worker` targets and the GitHub Actions backend build both error out
at `COPY --from=staff_finding` with a missing-named-context failure, before
any image is produced.

**Requires the `docker-buildx` plugin (BuildKit).** Without it, `docker
compose build` prints `Docker Compose requires buildx plugin to be
installed` and silently falls back to the legacy builder, which does **not**
apply `landing-page/.dockerignore` correctly — the build context balloons to
several GB (it'll include `node_modules`, the Python `.venv`, the `neon/`
submodule's own `node_modules`/demo assets, and `scripts/stored_models`) and
builds take much longer than they should. Install with
`brew install docker docker-compose docker-buildx colima` (or Docker
Desktop, which bundles buildx already) and confirm with `docker buildx
version` before assuming a slow/huge build is a real problem rather than a
missing plugin.

For local Compose runs, `scripts/stored_models` is likewise excluded from the
image (`landing-page/.dockerignore`) and instead backed by a named volume
(`stored_models:/app/scripts/stored_models`) mounted on both `backend` and
`worker`.

**Resource requirements: at least 8GB RAM, 4 CPUs for the Docker host/VM.**
Confirmed by actually running a real predict job through the containers —
with the default Colima allocation (2GB), `text-service`'s Kraken/HTR
segmentation step got SIGKILL'd by the VM's OOM killer mid-request
(`docker compose ps` shows `Exited (137)`, easy to mistake for an
application bug rather than an OOM kill). `worker` (YOLO inference) and
`text-service` (Kraken segmentation + HTR) are the two memory-heavy
containers; `backend`/`ic`/`redis` are comparatively light. `paco-classifier-service`
(TensorFlow sliding-window inference over a full page) is the third. On the cluster
it peaked at ~1Gi over 14 days (Prometheus, to 2026-10-04). `text-service` is the
heaviest per request: normal jobs peak at 0.9–1.4Gi, but both environments were
OOMKilled mid-job at the old 2Gi limit, so its limit is now 3Gi. If you see a service
unexpectedly exit with code 137 mid-job, check available memory before
debugging application code.

`text-service`'s recognition model (Tridis, via `htrmopo`) is baked into
the image at build time (both Compose and the CI-built image share the same
`text-service/Dockerfile`), matching local dev's one-time manual
`htrmopo get 10.5281/zenodo.10788590` step — without it, text-finding
silently runs in stub mode (segmentation/YOLO still work, OCR returns no
syllables, with a `"STUB — no recognition model installed"` log line as the
only sign). The Zenodo record currently serves the file as
`Tridis_v2_Medieval_EarlyModern.mlmodel`, which doesn't match the
auto-discovery glob (`mothra-text`'s `run_pipeline.py`) expecting the exact
name `Tridis_Medieval_EarlyModern.mlmodel` — `text-service/Dockerfile`
renames the file post-download to work around this; if a future Zenodo
update changes the filename again, re-check that rename step still matches.

**Prefer redeploying the whole stack together over recreating one service at
a time.** Recreating just `text-service` (e.g.
`docker compose up -d --no-deps --build text-service`) while `worker` keeps
running left `worker` holding a stale connection to the now-gone old
`text-service` container — its next task sat idle instead of failing fast,
occupying a worker thread until `worker` was manually restarted. Root cause:
`text_api.py`'s `_stream_multipart()` passed `urlopen(..., timeout=600)` —
a 10-minute *per-read* socket timeout, not a hard deadline, so a peer that
goes unreachable mid-connection can tie up a thread for the full 600s before
Python ever raises. Fixed by lowering that default to 120s (real single-image
text-finding calls complete in well under a minute; `batch_api.py`'s
multi-file batch call already passes its own explicit, much larger timeout
and is unaffected). 120s is still slower than ideal for this failure mode —
restarting dependents together after any redeploy (Compose or `kubectl
rollout restart`) remains the safer habit.

---

## Key files

| Path | Role |
|---|---|
| `landing-page/scripts/main.py` | FastAPI app, CORS, mounts routers |
| `landing-page/scripts/auth_api.py` | Auth endpoints incl. refresh-token issuance/rotation/logout, `init_db()`/`_migrate_db()` (schema init/migration, called explicitly by `migrate.py` -- not at import), project CRUD, image storage |
| `landing-page/scripts/migrate.py` | One-shot DB migration entrypoint (`init_db()`/`_migrate_db()`), run via `k8s/migrate-job.yaml` before backend/worker start |
| `landing-page/scripts/account_api.py` | Profile update, password change, account delete |
| `landing-page/scripts/projects_api.py` | Project CRUD, export/duplicate, activity/log-download endpoints |
| `landing-page/scripts/images_api.py` | Project image upload/fetch/delete endpoints |
| `landing-page/scripts/ic_api.py` | Bridges to the Interactive Classifier service — `POST /projects/{id}/ic/start`, `POST /ic/{session_id}/complete` (exports with `finalize=false`, see **Workflow pipeline** step 2), `GET /projects/{id}/ic/sessions` (what `IcSessionPicker.tsx` lists), the `ic-xml` read endpoints, and the rest of the IC-step endpoints |
| `landing-page/scripts/ic_xml_store.py` | Writes `ic_xml_files` — the classifier XML an encode run consumed; called from `tasks_encode.py`, read back by `ic_api.py` |
| `landing-page/scripts/mei_store.py` | Writes `mei_files` (+ its `project_logs`/`activity_log` rows) — from the encode task as each page is built, and from `add_mei`; see **Job queue** |
| `landing-page/scripts/inference_api.py` | `POST /projects/{id}/predict` kickoff endpoint (enqueues `tasks_predict.py`), annotation CRUD |
| `landing-page/scripts/mei_api.py` | MEI file CRUD, Neon batch-editor edit-session bootstrap |
| `landing-page/scripts/cantus_api.py` | Proxies Cantus source lookups (incl. `siglum`) to the text-service |
| `landing-page/scripts/cu_api.py` | Bridge to Cantus Ultimus's MEI deposit inbox — submit/list plus the manuscript and folio lookups the submission page's pickers use. Stdlib only (no fastapi), raises `CuError` so it stays unit-testable under CI's minimal deps — see **Workflow pipeline** step 6 |
| `landing-page/scripts/cu_submission_api.py` | `POST /projects/{id}/mei/{mei_id}/cu-submit`, `GET /cu/manuscripts`, `GET /cu/manuscripts/{id}/folios`, `GET /cu/submissions` — the thin router over `cu_api.py`, mapping its error categories onto status codes |
| `landing-page/scripts/model_validation.py` | Validates uploaded YOLO checkpoints, derives text/music/staves class maps |
| `landing-page/scripts/config.py` / `config.yaml` | Centralized non-secret paths + service URLs, env-var overridable |
| `landing-page/scripts/celery_app.py` | Celery app instance/config incl. `beat_schedule` (hourly periodic cleanup); entrypoint for `celery -A celery_app.celery_app worker -B` |
| `landing-page/scripts/job_store.py` | Postgres-backed job state: create/status/events (incl. `params`/`retry_of`/`attempt`), `check_cancelled()`/`JobCancelled` cooperative-cancellation helper, staged uploads, encode session/manifest storage, `run_periodic_cleanup()` |
| `landing-page/scripts/jobs_api.py` | `GET /api/jobs/{id}/stream` (polls `job_events`, re-emits SSE frames), `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/retry` |
| `landing-page/scripts/tasks_predict.py` / `tasks_encode.py` / `tasks_text_batch.py` / `tasks_cleanup.py` | Celery tasks: YOLO inference / MEI-building / batch text-finding work / periodic `job_uploads`+`job_sessions` cleanup, run out-of-request |
| `landing-page/scripts/perf_log.py` | `stage_timer`/`timed` — per-stage `[timing]` lines in the job log and the resolved inference device; see **Where the time goes** below |
| `landing-page/scripts/staffline_stage.py` | Staffline detection stage (component filter → centerline fit → stave grouping), wraps the `staff-finding/` package; called from `tasks_predict.py`, writes `staffline_detections` — see **Staffline detection** above |
| `landing-page/scripts/pitch_stage.py` | Real pitch finding for the encode step — wraps the `pitch-finding/` submodule's algorithm #1, hands `build_mei()` a per-glyph pitch map + measured clef lines; called from `tasks_encode.py` — see **Pitch finding** below |
| `landing-page/scripts/staffline_adapter.py` | Converts `staffline_detections`' JSOMR records into `encode_to_mei.py`'s `StaveBbox` shape; used by `tasks_encode.py` |
| `landing-page/scripts/paco_api.py` | Bridges to `paco-classifier-service` (`classify_stafflines()`) — medieval-preset staffline/background layer separation, called from `tasks_predict.py`'s `_run_medieval_inference()`; see **Staffline detection** above |
| `landing-page/scripts/yolo_inference.py` | YOLO model loading/inference (`resolve_yolo_models`, `YoloModelSet`, incl. the split `infer_text_music()`/`infer_staves()` medieval-only methods) shared by the predict task and `batch_api.py` |
| `landing-page/scripts/encode_api.py` | `POST /api/encode-upload` / `/encode-batch` — kickoff endpoints, enqueue Celery tasks |
| `landing-page/scripts/encode_to_mei.py` | Core encoding logic: parse XML, estimate staves, build MEI, validate |
| `landing-page/scripts/batch_api.py` | `POST /text-batch/run` job-queue kickoff, `GET /text-batch/{id}/download`, `GET /sources/{id}/export`, and `GET /sources/{id}/cantus-bundle` (corrected-MEI zip for manual hand-off to `production_mei_files`) |
| `landing-page/src/lib/apiFetch.ts` | `apiFetch` (also drives the silent JWT-refresh-on-401 flow via `X-Refresh-Token`) / `apiFetchJobStream` — auth-aware fetch wrapper + job kickoff-then-stream helper, reports `job_id` via an `onJobId` callback |
| `landing-page/src/utils/mei.ts` | `latestMeiPerImage()` — newest MEI revision per page, what the Neon editor lists (see **Workflow pipeline** step 2) |
| `landing-page/src/components/workflow/CuSubmissionPage.tsx` | Step 6's submission surface: CU manuscript picker, per-page folio + status table, and the client-side sequential submit loop |
| `landing-page/src/types.ts` | All shared TypeScript types |
| `landing-page/src/components/AppRouter.tsx` | All view routing (switch on `view` string) |
| `landing-page/src/hooks/useIcSettings.ts` | IC step mode (auto/manual) + shared training set — see **Workflow pipeline** step 2 |
| `landing-page/src/utils/icQueue.ts` | Shared IC-queue helpers (`buildEncodePair`, `autoQueueImage`) used by both IC modes |
| `landing-page/src/hooks/useEncodingFlow.ts` | Encoding state: pending files, logs, MEI content; takes each page's `mei_id` from the job's `result` event (POSTs the MEI only for an older worker) |
| `landing-page/src/hooks/useProjectMutations.ts` | Project CRUD mutations |
| `landing-page/src/hooks/useAssetSection.tsx` | Shared state for grid tabs (selection, pagination, modal, drag) |

---

## Workflow pipeline (step order)

```
1. Create project, upload images ("use" selected images)
2. Interactive Classifier  →  view: "ic" (manual) / "ic-auto" (auto)
3. IC completion / upload XML output  →  view: "ic-completion"
4. Encoding (GameraXML → MEI via encode_to_mei.py)  →  view: "encoding-processing"
5. Neon.js batch editor for human correction  →  view: "neon-editor"
6. Send to Cantus Ultimus  →  view: "cu-submission" (submit for review, or download the zip bundle)
```

`stepsUnlocked` on the project record gates which steps are accessible. It increments as each step completes and is persisted via `PUT /api/projects/{id}`.

**Step 2 has two modes, chosen before the pipeline runs.** The "Classifier
settings" column of the project page's settings box (`IcSettingsSection.tsx`,
rendered beside the "CantusDB settings" column inside `CantusSourcePanel.tsx`)
holds an auto/manual switch plus the shared training set (built-in presets from `GET /api/ic/training-presets` +
uploaded GameraXML), in state at `useIcSettings.ts`. Both used to live on the
IC page itself — a "training set" popover in its top bar and a "queue all
available" button in its filmstrip — and were moved here so the choice is made
once, alongside image/model selection, rather than mid-classification.
- **auto** (default) → view `"ic-auto"` (`IcAutoQueue.tsx`): no classifier
  interface at all. Every pending page is classified server-side through
  `POST /projects/{id}/ic/auto-queue` (sequentially, as the old "queue all
  available" did) and the resulting queue goes straight to
  `"encoding-processing"`. Needs a non-empty training set — classify has no
  training pool otherwise — so `ProjectDetail.tsx` greys out Continue
  (`autoIcNeedsTraining`, checked at steps 0 and 1) until one is picked, rather
  than letting a whole detection run be spent first. Because auto is the
  default, that greyed-out Continue is what a brand-new project sees until
  training data is picked or the switch is flipped to manual. It still carries
  the same **"saved sessions"** reopen entry the manual classifier has
  (`IcSessionPicker`, wired to `AppRouter`'s `resumeIcSessions` → view `"ic"`):
  reopening is a deliberate choice of specific pages, so it must not depend on
  the IC mode — previously the picker lived only inside
  `InteractiveClassifier.tsx`, which auto mode never shows, leaving IC's own
  iframed manage page (one session at a time) as the only way in. Picking
  sessions mid-pass abandons the automatic run the same way "back to project"
  does.
- **manual** (the pre-existing behaviour) → view `"ic"`: the classifier opens
  per page, and the training set above is pre-selected in each page's
  create-session screen via the `ic:prefill-training` postMessage. No selection
  made ⇒ no prefill, and the classifier's own defaults stand.

`AppRouter.tsx`'s `goToIc()` picks the view from the mode, so every ordinary
route into step 2 (Continue, the completion page, the progress sidebar) honours
it. Resuming a saved session from "manage IC sessions" always opens `"ic"`
regardless of mode — the user picked that session explicitly.

**In manual mode, an IC session is never ended by mothra at all.** IC's
`POST /sessions/{id}/complete` normally moves a session `CLASSIFYING → EXPORT`,
which is terminal and read-only — and IC's `lookup()` treats an `EXPORT`
session as *not* resumable, so `ic/start` stages a fresh one for that page.
`POST /api/ic/{session_id}/complete` therefore calls it with
**`finalize=false`** (an `ic/`-side parameter, see `ic`'s `complete_session`;
IC's own in-iframe export button passes it too whenever IC is running
embedded), so the export is a snapshot and the session stays editable and
resumable *after* encoding. The backend refuses to start against an IC
whose OpenAPI schema shows that parameter missing (`ic_api.py`'s
`verify_ic_finalize_support()`, called from `main.py`'s startup section):
such an IC ignores the unknown query param and finalises, stranding the
page's corrections with no error raised anywhere. Only a *positive*
detection aborts -- an unreachable or unreadable IC warns and continues,
since backend and ic are applied together and a startup abort on "IC isn't
up yet" would CrashLoopBackOff the whole backend on an ordinary deploy
race. `MOTHRA_IC_COMPAT_CHECK=0` bypasses it without a redeploy, and CD now
rolls `ic` out and waits for it *before* applying `backend.yaml`. Before that, encoding a page silently retired the
session behind it: re-entering step 1 for that page — the usual route being
the project page's progress bar — got a blank new session instead of the
corrections, and since an encoded page is also filtered out of
`pendingIcImages()`, the IC view had nothing to show but its "already
encoded" empty state. The IC view now carries a **"saved sessions"** button
(the empty state's reads "reopen a saved session") opening
`IcSessionPicker.tsx` — mothra's own multi-select picker, backed by
`GET /projects/{id}/ic/sessions` (a camel-cased proxy of IC's own
`GET /sessions?project_id=`, sharing `_ic_project_sessions()` with the
session-count endpoint). **Several sessions can be reopened at once**: every
picked page joins the filmstrip alongside the still-pending ones, which is
what it's built for — so reclassifying a folio range doesn't mean one trip
through the project page per page. It resolves each session against the
project's own images, so rows carry the real page thumbnail and the ones
`AppRouter` would have to refuse (page deleted, or no recorded image id)
can't be selected in the first place. `AppRouter.tsx` holds
`resumeIcSessions` as a **list** and keys `<InteractiveClassifier>` on the
joined session ids, so picking from inside the view actually remounts it
(`initialImageName` is only read by a lazy `useState` initializer);
`IcSessionUnavailable` is now only reachable when *nothing* resolved, i.e.
from the project page's `IcSessionsModal`, which still iframes IC's own
manage page (list + delete + open one).

Queueing a page likewise doesn't export it: it only records
`{image, sessionId}`, and `handleEncodeBatch` exports each queued session then
builds its `buildEncodePair()` pair — so the GameraXML snapshot is taken
*after* any edits made to a page following its queueing. The same deferral
covers IC's in-iframe "queue page"/auto-export path (`ic:auto-export`), which
hands completion to the host rather than doing it itself. Note the queue list
itself is still component-local state, so leaving the view drops the
checkmarks — but the sessions behind them survive and resume with their
corrections intact, so re-queueing is a click.

**Deleting a glyph in IC only sticks if mothra asks the iframe to commit it.**
IC's delete is a client-side soft delete: the id lives in the iframe's own
Zustand store, hidden from IC's grid but still in the *backend's* working set,
and the only thing that ever committed it was IC's own Export button — which
mothra never presses, since `handleEncodeBatch` exports server-to-server via
`POST /api/ic/{id}/complete`. So every glyph the user deleted came back in the
GameraXML and turned into a neume in Neon. `InteractiveClassifier.tsx`'s
`flushDeletions()` fixes this by posting `ic:flush-deletions` into the frame and
awaiting IC's `ic:deletions-flushed` reply (`ic/frontend`'s
`useFlushDeletions.ts`, which runs the same `commitSoftDeletes()` the Export
button does). **It must run while that page's frame is still alive** — the
staging effect re-keys the iframe on every page change, which drops the ids on
the floor — so it fires before a filmstrip page change, before queueing, before
the batch export (a queued page can still be corrected, that being the point of
deferring the export), and on the two exits that unmount the view ("back to
project", opening a saved session). A classifier that never answers (an IC build
predating the handshake) doesn't block the queue: the first request times out
after 8s, warns visibly, and marks the handshake unsupported for the rest of the
view so later page turns don't stall too.

`ic/auto-queue` (auto mode) still finalises, deliberately: it creates its
session server-side via IC's `POST /sessions`, which — unlike `/staging` —
takes no project/image id, so IC could never map it back to a page for
"manage IC sessions" to resume. Leaving those in `CLASSIFYING` would only
accumulate unreachable sessions.

**The XML each page was encoded from is kept as a project artefact.**
`ic_xml_store.py`'s `store_ic_xml()` files it in `ic_xml_files` keyed to the
page (`image_id` first, name only as a fallback), delete-then-insert so a
re-encode supersedes rather than accumulating. It is called from
**`tasks_encode.py`'s `_encode_one()`**, right after `parse_gamera_xml()`
succeeds — deliberately *not* from the IC export bridge: that bridge can be
reached with no encode following, IC's own in-iframe export streams straight
to the browser without mothra seeing it, and the step-3 "upload XML output"
path never touches IC at all. "Was encoded" is the only rule that holds for
every path in, the glyph count is then the parse's own rather than a
string-count guess, and writing before the rest of the pipeline can fail
leaves a failed encode's input inspectable. `ic_complete` still takes
optional `{projectId, imageId, imageName}` page context, now only so it can
check the caller owns the project (`session_id` alone doesn't say whose it
is).

The files show up in the project page's "Generated files → Classifier XML"
sub-tab (`IcXmlTab.tsx`) and in `GET /projects/{id}/export`'s zip under
`ic-xml/`. The list rides along with the project payload but **the XML body
does not** — a page's export is megabytes of RLE glyph masks, so
`view`/`download` fetch it per file from
`GET/DELETE /api/projects/{id}/ic-xml/{xml_id}`. Deleting a file there removes
mothra's copy only; the IC session is untouched, so re-encoding brings it
back.

**`mei_files` is append-only, so the Neon editor lists one revision per
page.** Re-encoding a page — exactly what reopening its session and pressing
"encode batch" again does — INSERTs a second row rather than replacing the
first (the cantus-bundle export depends on that history, picking each image's
latest revision server-side), so the batch editor used to show the same page
twice with the stale revision first. `AppRouter.tsx` passes it through
`utils/mei.ts`'s `latestMeiPerImage()` instead — newest `createdAt` per page
(`imageId`, else `imageName`), each page keeping the slot it already had, and
the same deduped list feeds `originalMeiFiles` so the completion page's
compare pairs one original per page. Non-destructive: earlier revisions stay
in the MEI-files tab, where the history is the point. This is why the project
payload now carries `mei_files.created_at` as `createdAt`, ordered
`created_at ASC` — correcting in Neon updates a row in place, so multiple rows
only ever mean multiple encodes.

**Step 6 submits to Cantus Ultimus directly.** This used to be impossible —
DDMAL/cantus was GET-only, so the step downloaded a zip for a maintainer to
commit into `DDMAL/production_mei_files` and index by hand. CU has since gained
a deposit inbox (`POST`/`GET /api/mei-submissions/`, its
`views/mei_submission.py`), so "send to Cantus Ultimus" now opens the
`"cu-submission"` view (`CuSubmissionPage.tsx`), which files each page's MEI as
a **PENDING** record for a CU admin to publish, request a correction on, or
refuse. Nothing Mothra sends can become public on its own; the credential
cannot publish, only deposit.

The zip export (`GET /api/projects/{id}/sources/{sourceId}/cantus-bundle`,
corrected MEI renamed `{siglum}_{folio}.mei` plus a hand-off `README.txt`)
**stays**, reachable from inside that view — it is still the only route for
anything CU will not accept. It remains a fast synchronous zip build with no
Celery task, as before.

What crosses the boundary, and what CU does with it:

| | |
|---|---|
| Auth | `Authorization: Token <key>` — a DRF token for CU's `mothra` service account (`manage.py create_deposit_user`), holding only `add_meisubmission`/`view_meisubmission`. Throttled by CU at **300/hour**, shared by every Mothra user |
| POST body | `manuscript_id`, `folio_number`, `mei`, `submitter` (the Mothra username, from the JWT — never client-supplied), `comment` |
| Idempotency | CU answers **`200` with the existing record** when byte-identical content is already pending, `201` when it filed a new one. A re-run therefore cannot duplicate a review, which is what lets "submit all" be a plain client-side loop |
| Rejections (`400`) | unknown manuscript; a folio not on that manuscript (its chants need importing on CU first); **a folio with no `image_uri`**; MEI that CU's `MEIParser` cannot parse or that has zero neumes |
| Statuses | `PENDING → PUBLISHING → PUBLISHED \| CORRECTION_REQUESTED \| REFUSED`, plus `SUPERSEDED`. A correction is a **new** submission, not an edit, so history is free |

Implementation notes that are easy to get wrong:

- **`cu_api.py` imports no fastapi, deliberately.** It raises its own
  `CuError(message, category=...)` (paco_api.py's model) and
  `cu_submission_api.py` maps categories onto status codes at the edge. CI
  installs only pytest/Pillow/PyYAML/staff-finding, so a module importing
  fastapi cannot be unit-tested at all — the same split, for the same reason,
  as `neon_manifest.py` vs. its router.
- **Mothra stores nothing about submissions.** There is no submissions table;
  status is re-read from CU on demand and matched back to pages on
  `(manuscript_id, folio_number)`. CU **canonicalizes folio numbers** (`1r` is
  stored as `001r`), so that match goes through `utils/folio.ts`'s
  `matchCanonicalFolio`, not string equality.
- **Uncorrected MEI is submittable**, unlike the zip export's `corrected=1`
  filter — CU's admin review is the gate. The `corrected` flag instead rides
  along in the submission `comment`, together with project and page name: CU's
  review queue shows only manuscript/folio/submitter/timestamp, so that comment
  is the reviewer's only provenance.
- Only the **latest** revision per page is sent (`mei_files` is append-only) —
  the frontend picks it with `latestMeiPerImage()`, the same dedupe the Neon
  editor uses.
- **CU's manuscript picker cannot show every valid target.** `GET /manuscripts/`
  filters `public=True`, while the deposit serializer deliberately does not (a
  manuscript being OMR'd is normally still unpublished). Hence the
  type-the-id-directly escape hatch on the submission page.

---

## Frontend patterns

- **View routing**: add a new string literal to the `View` union in `types.ts`, then add a `case` in `AppRouter.tsx`
- **Upload handlers**: defined inline in `AppRouter.tsx`, passed down as props — `onUploadImage` calls `POST /api/projects/{id}/images` with `FormData`
- **Auth headers**: always use `authHeaders()` from `useAuth.ts` — it adds `Authorization: Bearer {token}` from localStorage
- **Image display**: use `<AuthImage>` for any authenticated image URL (fetches with auth and converts to blob URL)
- **Modals**: use `Modal.tsx` as the base (`fixed inset-0 z-50 bg-black/60` overlay pattern)
- **Grid tabs**: use `useAssetSection` hook for selection, pagination, drag state, and upload modal visibility

---

## Backend patterns

- All routers share `get_db_conn()` and `get_current_user()` from `auth_api.py` — import from there
- Image bytes stored directly in `project_images.data BYTEA` — no file system or S3
- `/predict`, `/encode-upload`, `/encode-batch`, `/text-batch/run` all run as Celery tasks (`tasks_predict.py`/`tasks_encode.py`/`tasks_text_batch.py`); kickoff endpoints validate synchronously, create a `jobs` row (with `params=` set to the exact kickoff kwargs, for retry), enqueue, and return `{"job_id": ...}` — see **Job queue** above
- Encode job output (`mei_bytes`, `stem`, `manifest`) lives in the `job_sessions` Postgres table, read by `GET /mei/{id}` / `GET /manifest/{id}` — no more in-memory `_sessions` dict or `MANIFEST_DIR` tempfiles
- **Routes are plain `def` unless they must `await`.** FastAPI runs a `def` route in its
  threadpool but an `async def` one on the event loop, so a psycopg2 query, a Celery
  `apply_async` (a Redis round-trip) or a urllib call inside `async def` stalls every request
  the process is serving — the k8s probes included, whose timeout is 1s. On the first
  production run after the Python 3.12 upgrade, both backend probes timed out exactly as a
  predict and an encode were kicked off, and the encode's SSE stream never reached the
  backend; `ic/auto-queue` (three blocking IC round-trips, one the kNN classify) and the
  predict/encode kickoffs were all `async def`. Locally that pattern held `/healthz/live` for
  up to 2s and serialized the auto-queue calls; as `def` routes the worst probe was 8ms. Read
  uploads with `file.file.read()` in a `def` route. Only `stream_job` (an async generator)
  and `put_mei_content` (awaits `request.body()`, then `asyncio.to_thread`s its DB work) stay
  `async`. `tests/test_no_blocking_io_in_async_routes.py` fails on a known-blocking call made
  directly inside any `async def`.

---

## Build

```bash
cd landing-page
npm run build        # builds Neon submodule first, then tsc + vite build
npm run lint         # eslint
npm run format       # prettier --write src/
```

The build also compiles the embedded Neon.js editor from the `neon/` submodule — this step requires `yarn` and sets `NODE_OPTIONS=--openssl-legacy-provider`.

---

## Testing

`.github/workflows/tests.yml` runs on every push, to any branch — the
staff-finding algorithmic suite (`staff-finding/scripts/test_group_staves.py`
+ `script_tests/`, as several separate `pytest` invocations rather than one
combined run — see the workflow's own comments for why) and
`landing-page/scripts/tests/`. It checks out **one** submodule,
`pitch-finding`, because `tests/test_pitch_stage.py` drives the real
pitch-finding algorithm end-to-end (and self-skips without it); `ic/`, `neon/`,
`mothra-text/` and `paco-classifier/` are large, weights-carrying, and
exercised by nothing in this workflow. It is not yet configured as a required status
check in the repo's branch protection settings for `main` — that is a
separate, repo-admin-level step, done in GitHub's own UI, not this file.

---

## Where the time goes (per-stage timing)

Predict and encode jobs emit `[timing]` lines into the same job log
`ProcessingPage.tsx` already renders, via `landing-page/scripts/perf_log.py`'s
`stage_timer(publish, label, **detail)` / `timed(label, **detail)`. Add one
around any new stage; both are guaranteed never to raise and never to swallow
the wrapped block's exception, because every stage they wrap is allowed to
fail softly and report its own failure.

What's measured today, per page: image decode, the text/music YOLO pass, the
concurrent classifier+stave pass (paco and the stave YOLO split apart, since
they run on different machines *and* different devices), staffline detection
(with the stave-box count it iterated — that loop is linear in it), and
text-finding; then a per-image and a per-job total. The encode task times the
GameraXML parse, hint resolution, pitch finding, `build_mei`, and the
manifest/session write. The auto-IC pass has no job-queue stream of its own, so
`ic_api.py` returns its three IC round-trips' timings in the `auto-queue`
response body and `utils/icQueue.ts` logs them to the browser console.

**`resolve_yolo_models()` also logs the resolved device** (`describe_device()`,
e.g. `cuda (NVIDIA H100L-1-12C MIG 1g.12gb)`). Before this there was no way at
all to tell a GPU run from a CPU fallback except by how slow it was — and only
YOLO uses the GPU. Everything else in the pipeline is CPU by construction:
`paco-classifier-service` pins plain `tensorflow` (not `[and-cuda]`) and gets no
GPU node, `text-service/Dockerfile` installs the CPU-only torch wheel
deliberately, and `staff-finding`/`pitch-finding`/IC are numpy/scipy throughout.

`paco-classifier-service` additionally reports its own server-side split in the
terminal `result` SSE frame (`_timing_summary`) — how much of a `/classify` call
was loading the two Keras `.h5` autoencoders (memoized, so near zero after the
first request) versus the sliding-window inference, plus the patch and model-call
counts (`model_calls` counts the 2-patch chunks, see **Running locally**).
`paco_api.classify_stafflines()` collects it through the optional `timing_out`
out-param (additive on both sides: an older service simply sends no `timing`
key, and a malformed one is ignored rather than failing the call).

## Performance: what was slow, and what was done about it

Measured 2026-09-24 on three MS234 pages (staging, warm). Per page: paco classify
**13–15s**, text-finding **17–34s**, staffline detection ~2s, and both YOLO passes
together **~0.25s**. The GPU was never the bottleneck — over 99% of a predict job is
CPU work in `text-service` and `paco-classifier-service`. Anyone investigating
"why is this slow" should start from the `[timing]` lines in the job log (see
**Where the time goes** above), not from the model or the GPU.

**Measured outcome of the two optimisations below: both were smaller than expected, and
the measurement says why.** paco is **compute-bound, not overhead-bound** — ~167ms per
256x256 autoencoder forward on 2 cores, so batching away Keras's per-call overhead bought
only ~1.1x (output byte-identical, verified by hash). And text-finding is **~80% Kraken
BLLA segmentation** (23s/page) with HTR only 2-7% (0.5-2s) — so caching the recognition
model and skipping HTR for pre-filtered lines both target a small slice. What is left in
both services is raw CPU forward-pass time. **The real lever is GPU access for
`text-service` and `paco-classifier-service`, not more code tuning** — today only `worker`
gets the MIG slice.

**`paco-classifier` batches its sliding window.** `process_image_msae()` used to call
`model.predict()` once per patch **per model** with a batch of exactly 1 — 84 Keras
calls for a 1064×1342 page. It now batches one sliding-window row per call and uses
`model(x, training=False)` (same inference arithmetic, without the per-call dataset/
callback plumbing). Per-row batching bounded memory well enough under Keras 2; under
Keras 3 it does not, so `paco-classifier-service` caps each call at 2 patches from the
outside (see **Running locally**). The `(row, col)`
arithmetic is preserved **exactly**, quirks included — `row` was reassigned inside the
inner loop so the bottom-edge clamp stuck for that row, and the column loop ranges over
the *unpadded* width while rows use the padded height. The submodule's
`tests/test_recognition_engine_batching.py` pins this against a transcription of the
original loop and demands byte-identical output; it stubs TensorFlow, so it runs without
a TF install. `load_model()` is also memoized per (path, mtime, size).

**`mothra-text` caches its recognition model and filters before OCR.**
`models.load_any()` ran once per page (and once per folio in `/batch-run`); it is now
process-wide, keyed by `(model, device)`. The lock around it guards **inference too** —
kraken's `TorchSeqRecognizer` keeps per-inference state on the object, so a shared
instance without one can corrupt transcriptions across threads. Separately, the
music-overlap and off-main-text-area filters moved from after Stage 3 to before it: both
decide purely on `node.bbox`, so every line they dropped had been needlessly OCR'd. Their
relative order is load-bearing (`_main_text_area` is computed from whichever nodes survive
the music filter). The `"text"` field in the dropped-line payloads is now always `""`;
nothing reads it.

**Thread pools are pinned to the cgroup quota.** `nproc` reports the host's 8 CPUs inside
every container while the quota is 2–3, and torch/TF size their intra-op pools from the
former — which buys cfs throttling, not parallelism. `k8s/{,staging/}text-service.yaml`
and `.../paco-classifier-service.yaml` set `OMP_NUM_THREADS` (plus `MKL_NUM_THREADS` /
`TF_NUM_INTRAOP_THREADS`) to match each pod's own `limits.cpu`. **Keep them in step** —
raising a CPU limit without raising these leaves the extra cores unused.

Kraken's **segmentation** model is cached the same way. `blla.segment(model=None)` loads
the bundled default *inside* the call, so every page paid a load before any segmentation
ran; `_default_segmentation_model()` reproduces kraken's own resolution
(`vgsl.TorchVGSLModel.load_model(resources.files("kraken")/"blla.mlmodel")`) once per
process. It returns `None` on any failure, which falls through to
`blla.segment(model=None)` — i.e. the old per-page behaviour — because this reaches into
another project's resource layout and must degrade rather than break when a kraken
upgrade moves things.

## Things that don't exist yet (planned)

- Health/status page — no way to check backend/Postgres/Redis/Celery-worker/IC/text-service
  liveness from the app; not implemented
- IIIF manifest import — no way to bulk-import project images from a IIIF manifest URL; not
  implemented (single-file/PDF upload via `images_api.py`'s `POST /projects/{id}/images` is
  still the only ingestion path)

## Things that have been implemented (no longer placeholders)

- **Job queue** — `/predict`, `/encode-upload`, `/encode-batch`, `/text-batch/run` all run as
  Celery tasks with Postgres-backed status/progress (`jobs`/`job_events`); see **Job queue** above
- **Job cancellation** — `POST /api/jobs/{id}/cancel` combines `celery_app.control.revoke()` with
  a cooperative in-task check, since the worker's `--pool=threads` config means `terminate=True`
  can't actually kill an already-running task; see **Job queue** above
- **Job retry** — `POST /api/jobs/{id}/retry` replays a failed job's stored `params` as a new,
  lineage-tracked job; see **Job queue** above
- **Periodic job_uploads/job_sessions/neon_manifests cleanup** — the worker's embedded Celery
  beat scheduler runs `tasks_cleanup.py`'s `cleanup.run_periodic` task hourly (`celery_app.py`'s
  `beat_schedule`); previously `job_store.py`'s `cleanup_stale_uploads()` (typo now fixed --
  was `cleanup_stale_uplaods`) and `cleanup_stale_sessions()` only ran once at backend startup,
  and Neon-editor manifest cleanup was a backend-only, non-Celery disk sweep
  (`auth_api.cleanup_stale_neon_manifests`) since it cleaned the backend container's own local
  disk, which a task running on the worker pod couldn't reach. mothra#230 moved manifests into
  Postgres (`neon_manifests`), so `job_store.cleanup_stale_neon_manifests` now joins the same
  Celery-beat sweep as everything else; see **Job queue** above
- **Real health endpoints** — `GET /healthz` (readiness, checks Postgres + Celery broker) and
  `GET /healthz/live` (liveness, no dependency check) on the backend; `GET /healthz` on
  text-service. k8s probes now use `httpGet` instead of bare `tcpSocket`; see **Deployment** above
- **One-shot DB migration** — `landing-page/scripts/migrate.py` runs `init_db()`/`_migrate_db()`
  explicitly, once per deploy, via `k8s/migrate-job.yaml` (applied and waited-on by
  `build-images.yml`'s `deploy` job before `backend`/`worker` are applied). `auth_api.py` no
  longer runs these as an import-time side effect — importing it just defines the functions;
  see **Deployment** above
- **Real JWT refresh** — a separate, rotating, revocable refresh token (`refresh_tokens` table)
  replaces the old `/api/auth/refresh`, which depended on the very access token it was meant to
  refresh and so never worked once that token actually expired; see **Backend** above
- **Cantus Ultimus MEI submission** — step 6 POSTs each page's MEI straight into CU's
  deposit inbox (`cu_api.py`/`cu_submission_api.py` → CU's `POST /api/mei-submissions/`) as a
  pending record for admin review, replacing the manual "download a zip and hand it to a
  maintainer" flow. CU **does** have a write API now, contrary to what this file said before;
  the zip export survives as the fallback for anything CU won't accept. Needs `CU_API_URL` +
  `CU_DEPOSIT_TOKEN`; see **Workflow pipeline** above
- **Batch encoding** — `POST /api/encode-batch` (`batch_api.py`/`tasks_encode.py`) handles multiple XML+image pairs in one job
- **Batch text-finding logs/activity parity** — `tasks_text_batch.py` now captures and persists
  per-folio `log_text` on each `text_alignments` row (scoped between `folio_result` boundaries, with
  the batch-global preamble landing on the first folio), matching `text_api.py`'s single-folio
  `/predict` path — previously hard-coded to `""`, which is why the Detected text viewer's "view
  logs" always showed "no logs recorded for this run". It also now calls `_log_activity(...,
  "text_batch_run", ...)` once per batch run, mirroring `tasks_predict.py`'s `"predict_run"` entry —
  previously batch text-finding runs left no trace in a project's `activity_log`/exported
  `activity_log.txt` at all. Note: neither of these feeds `GET /projects/{id}/logs/download`'s
  `encoding_logs.txt` (that file is unrelated — sourced from `project_logs`'s encoding-step rows,
  see **Workflow pipeline** step 4); surfacing text-finding logs in that zip export would be a
  separate, not-yet-implemented feature.
- **Real pitch finding** — MEI `<nc>` pname/oct now comes from the `pitch-finding/`
  submodule's algorithm #1 (per-class ink-centroid anchor, neume decomposition, the
  page's own detected clef and its measured staff line) via
  `landing-page/scripts/pitch_stage.py`, instead of `encode_to_mei.py`'s
  bbox-center-against-an-assumed-clef placeholder — which survives as a per-glyph
  fallback. Still a prediction, not a validated transcription (no pitch ground
  truth exists, and clef octave register is still a placeholder); see
  **Pitch finding** above
- **YOLO inference** — `POST /api/predict` is live; `ModelTab` `.h5` uploads are wired up
- **Stave detection** — `estimate_staves_from_glyphs()` in `encode_to_mei.py` uses real staff-line glyph clustering (primary) with neume Y-gap clustering as fallback; `parse_staves()` / `parse_yolo_stave_hints()` handle YOLO-format stave detections
- **Staffline detection** — `POST /api/predict` runs connected-component filtering, centerline fitting, and stave grouping on stave-class YOLO boxes (`staffline_stage.py`, wrapping the `staff-finding/` package); results are `tasks_encode.py`'s preferred stave source ahead of `parse_yolo_stave_hints()` — see **Staffline detection** above
- **Staffline/background layer separation (medieval preset)** — the stave model now runs on a
  TensorFlow-classifier-isolated stafflines layer instead of the raw page, via the standalone
  `paco-classifier-service` (wraps the `paco-classifier/` submodule), called concurrently with the
  text/music YOLO pass from `tasks_predict.py`'s `_run_medieval_inference()`; falls back to
  raw-page stave detection if the service is unreachable — see **Staffline detection** above
- **SSE/streaming for encoding** — `ProcessingPage.tsx` streams real log lines when given a
  `streamRequest`, which every current `AppRouter` call site passes. The fake `setTimeout`
  timer path that used to sit dormant behind `if (streamRequest) return;` is gone (removed
  2026-08-17, see `documentation_allons-y/ALPHA_TRANSITION_PLAN.md`'s Phase 3 SAFE list) — any
  future call site that omits `streamRequest` now gets no progress animation at all rather than
  a silent fake one, since nothing rebuilds that fallback path
- **Annotation overlay viewer** — `AnnotationsTab.tsx` renders YOLO bounding boxes on top of the source image
- **Project export (zip)** — `GET /api/projects/{id}/export` bundles MEI files + manifest into a ZIP; a second endpoint zips logs
- **Soft-delete + hard-delete** — `deleted_at` is the soft-delete flag; a separate hard-delete path does `DELETE FROM project_images` + `DELETE FROM projects` to purge BYTEA data

## Updating the bundled medieval models

`landing-page/scripts/assets/models/medieval/{text_music_detector_fulldata.pt,stave_detector_fulldata.pt}`
are committed to the repo via Git LFS so the "medieval manuscripts" preset
works out of the box, offline, with no HuggingFace token. When DDMAL retrains
these checkpoints:

1. Get the new `.pt` files (from HuggingFace, if you have access to the
   gated `DDMAL-lab/mothra-yolov11-checkpoints` repo, or wherever the retrain
   produced them).
2. Replace the two files in place at the path above and commit normally —
   `git add`/`git commit`/`git push` (Git LFS handles the upload
   transparently since `*.pt` is already tracked in `.gitattributes`).
3. No code changes needed — `landing-page/scripts/medieval_models.py`'s
   `resolve_medieval_model_paths()` always reads whatever is at that path.
4. If the new checkpoints use a different class ordering than
   `0=text,1=music` (text/music detector) or `0=staves` (stave detector),
   update `TEXT_MUSIC_CLASS_MAP`/`STAVE_CLASS_MAP` in `medieval_models.py` to
   match — see the merged 0/1/2 (text/music/staves) slot convention
   documented in that file.

For testing an unreleased checkpoint without committing it, set
`MOTHRA_MEDIEVAL_MODELS_DIR` to a local directory containing both filenames —
it takes priority over the bundled copies (see `resolve_medieval_model_paths()`).