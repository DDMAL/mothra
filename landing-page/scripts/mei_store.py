"""Writing ``mei_files`` rows -- shared by the encode task and ``add_mei``.

The encode task (``tasks_encode.py``'s ``_encode_one``) files each page's MEI
itself, as soon as it is built. It used to be the *browser's* job: the task
only wrote ``job_sessions``, and ``useEncodingFlow.ts`` POSTed
``/api/projects/{id}/mei`` from the job stream's ``result`` event. So if that
stream never reached the page -- which happened on the first production run
after the Python 3.12 upgrade, when the backend's event loop was blocked --
the job showed ``succeeded`` and the project had no MEI for it, and
``POST /jobs/{id}/retry`` refuses a job that succeeded. Now the ``result``
event carries the new row's ``mei_id``; the frontend skips its POST when it
sees one and keeps the POST only for a worker that predates this (no
``mei_id``), so a mixed rollout neither drops nor doubles a page.

``add_mei`` (``mei_api.py``) still exists for that fallback and for any other
client, and writes through :func:`insert_mei_row` too, so both paths produce
the same three rows: ``mei_files``, the ``project_logs`` "encoding" entry
behind ``encoding_logs.txt``, and the ``mei_produced`` activity entry.

Import-light like ``ic_xml_store.py`` and for the same reason: CI imports
``tasks_encode`` with no fastapi and no Postgres driver, so nothing here may
import either at module level.
"""
from __future__ import annotations

import uuid
from typing import Optional, Sequence

from auth_api import get_db_conn, release_db_conn


def image_in_project(cur, project_id: int, image_id: str) -> bool:
    """Whether ``image_id`` names one of ``project_id``'s own images.

    ``mei_files.image_id`` has no FK tying it to ``project_images(project_id,
    id)``, so the id has to be checked before it is stored."""
    cur.execute(
        "SELECT 1 FROM project_images WHERE id=%s AND project_id=%s",
        (image_id, project_id),
    )
    return cur.fetchone() is not None


def latest_identical_mei(cur, project_id: int, *, image_id: Optional[str],
                         image_name: Optional[str], xml_content: str) -> Optional[str]:
    """The id of the page's newest ``mei_files`` row if its XML is exactly
    ``xml_content``, else ``None``.

    What makes ``add_mei`` safe against a frontend from before server-side
    saving: such a page POSTs every encoded MEI that the task has *already*
    filed, byte for byte, so without this each one became a second identical
    revision. A page is matched the way the task files it -- by ``image_id``
    when there is one, else by name among rows that have no id."""
    if image_id:
        cur.execute(
            "SELECT id, xml_content = %s FROM mei_files WHERE project_id=%s AND image_id=%s"
            " ORDER BY created_at DESC LIMIT 1",
            (xml_content, project_id, image_id),
        )
    elif image_name:
        cur.execute(
            "SELECT id, xml_content = %s FROM mei_files WHERE project_id=%s"
            " AND image_id IS NULL AND image_name=%s ORDER BY created_at DESC LIMIT 1",
            (xml_content, project_id, image_name),
        )
    else:
        return None
    row = cur.fetchone()
    return row[0] if row and row[1] else None


def insert_mei_row(
    cur,
    project_id: int,
    *,
    name: str,
    xml_content: str,
    image_name: Optional[str],
    image_id: Optional[str],
    stave_source: Optional[str],
    logs: Optional[Sequence[str]],
) -> str:
    """Insert one MEI revision plus its log and activity rows on ``cur``.

    Does not commit and does no ownership or ``image_id`` check: the caller
    owns the transaction and decides what an unknown image id means (``add_mei``
    answers 400; the encode task drops the id rather than lose the page).
    ``mei_files`` is append-only, so a re-encode adds a revision; see
    CLAUDE.md's Workflow pipeline section."""
    mei_id = uuid.uuid4().hex
    cur.execute(
        "INSERT INTO mei_files (id, project_id, name, xml_content, image_name, stave_source, image_id)"
        " VALUES (%s,%s,%s,%s,%s,%s,%s)",
        (mei_id, project_id, name, xml_content, image_name, stave_source, image_id),
    )
    if logs:
        cur.execute(
            "INSERT INTO project_logs (project_id, log_type, content) VALUES (%s, %s, %s)",
            (project_id, "encoding", "\n".join(logs)),
        )
    # Same row auth_api._log_activity writes; not imported from there so this
    # module stays importable under tests' auth_api stub.
    cur.execute(
        "INSERT INTO activity_log (project_id, action_type, detail) VALUES (%s, %s, %s)",
        (project_id, "mei_produced", name),
    )
    return mei_id


def store_encoded_mei(
    project_id: Optional[int],
    *,
    name: str,
    xml_content: str,
    image_name: Optional[str],
    image_id: Optional[str],
    stave_source: Optional[str],
    logs: Optional[Sequence[str]],
    warn=None,
) -> Optional[str]:
    """File an encode job's MEI on its project; returns the new ``mei_files``
    id, or ``None`` if nothing was written.

    No project (an ad-hoc ``/api/encode-upload``) is a no-op. An ``image_id``
    that isn't the project's own is dropped, with a ``warn`` line, rather than
    failing the write: the page's MEI is what the user is waiting for, and a
    row matched by name only is still reachable.

    Never raises. A ``None`` return leaves ``mei_id`` out of the ``result``
    event, which sends the frontend down its old POST path -- so a failed write
    here degrades to the previous behaviour instead of losing the page.
    """
    if not project_id:
        return None
    con = cur = None
    try:
        con = get_db_conn()
        cur = con.cursor()
        if image_id and not image_in_project(cur, project_id, image_id):
            if warn:
                warn(f"[warn] image id {image_id!r} is not in project {project_id}; "
                     "saving the MEI without it")
            image_id = None
        mei_id = insert_mei_row(
            cur, project_id, name=name, xml_content=xml_content,
            image_name=image_name, image_id=image_id,
            stave_source=stave_source, logs=logs,
        )
        con.commit()
        return mei_id
    except Exception as exc:
        if con is not None:
            try:
                con.rollback()
            except Exception:
                pass
        if warn:
            warn(f"[warn] could not save the MEI to the project ({exc}); "
                 "the page will save it instead")
        return None
    finally:
        if cur is not None:
            cur.close()
        if con is not None:
            release_db_conn(con)
