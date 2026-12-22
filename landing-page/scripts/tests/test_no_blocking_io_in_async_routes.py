"""No blocking I/O directly inside an ``async def`` in the backend.

FastAPI runs a plain ``def`` route in its threadpool but an ``async def`` one
on the event loop itself, so a psycopg2 query, a Celery ``apply_async`` (a
Redis round-trip) or a urllib call inside ``async def`` stalls *every* request
the process is serving for as long as it takes -- the k8s probes included,
whose timeout is 1s. On the first production run after the dependency upgrade
the backend's readiness and liveness probes both timed out exactly when a
predict and an encode were kicked off, and the encode's SSE stream never
reached the backend at all; `ic/auto-queue` (three blocking IC round-trips,
one of them the kNN classify) and the encode/predict kickoffs were all
`async def`.

This is a static check (AST only, nothing imported), so it runs under CI's
minimal dependency set. It flags a call to any known-blocking helper made
directly in an ``async def`` body; passing the helper *by reference* to
``asyncio.to_thread(fn, ...)`` is fine and is not a call. If you need a new
``async def`` (e.g. to ``await request.body()``), move its sync work into a
helper and ``await asyncio.to_thread(helper, ...)`` -- see
``mei_api.put_mei_content``.
"""
from __future__ import annotations

import ast
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent

# Names whose call blocks on the network or a database. Matched on the
# callee's final name, so both `create_job(...)` and `job_store.create_job(...)`
# and `task.apply_async(...)` are caught.
BLOCKING_CALLS = {
    # Postgres (psycopg2)
    "db_cursor", "get_db_conn", "require_project_owner",
    "create_job", "claim_project_job", "stage_upload", "fetch_upload",
    "publish_event", "get_job_status", "get_events_since",
    "session_get", "session_put", "manifest_get",
    # Celery / Redis
    "apply_async", "delay", "revoke", "ensure_connection",
    # HTTP to IC / text-service / paco / CU
    "urlopen", "_post_multipart", "_get_json", "classify_stafflines",
}


def _callee_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _blocking_calls_in_async_defs(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and _callee_name(sub) in BLOCKING_CALLS:
                found.append(f"{path.name}:{sub.lineno} {node.name}() calls {_callee_name(sub)}()")
    return found


def test_backend_modules_found():
    # Guard against the glob silently matching nothing (e.g. a moved dir).
    names = {p.name for p in SCRIPTS_DIR.glob("*.py")}
    assert {"main.py", "jobs_api.py", "encode_api.py", "ic_api.py"} <= names


def test_no_blocking_calls_in_async_defs():
    offenders = []
    for path in sorted(SCRIPTS_DIR.glob("*.py")):
        offenders += _blocking_calls_in_async_defs(path)
    assert not offenders, (
        "blocking call(s) on the event loop -- make the route a plain `def`, or "
        "wrap the work in `await asyncio.to_thread(...)`:\n  " + "\n  ".join(offenders)
    )


def test_checker_catches_a_blocking_call(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import asyncio\n"
        "async def route():\n"
        "    with db_cursor() as (con, cur):\n"
        "        pass\n"
        "    task.apply_async(kwargs={})\n"
        "    await asyncio.to_thread(create_job, 1)\n"   # by reference: allowed
    )
    hits = _blocking_calls_in_async_defs(bad)
    assert sorted(h.split(" calls ")[1] for h in hits) == ["apply_async()", "db_cursor()"]
