"""The encode task files each page's MEI itself (mei_store.py).

Before, only the browser saved it, from the job stream's ``result`` event, so
a stream that never reached the page left a succeeded encode with no MEI in
the project. These tests pin the server side of the fix:

- ``store_encoded_mei`` writes the same rows ``add_mei`` does, drops an image
  id that isn't the project's, and never raises (a failure returns ``None``,
  which sends the frontend back to its POST fallback);
- ``_encode_one`` calls it exactly once per page, with the item's own log
  lines prefixed the way ProcessingPage.tsx prefixes them, and puts the new
  ``mei_id`` in the ``result`` event -- or leaves it out when nothing was
  written.

No DB, no Celery: same sys.modules stubs as test_resolve_hints_staleness.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_resolve_hints_staleness import _install_db_free_stubs  # noqa: E402

_install_db_free_stubs()

import mei_store  # noqa: E402
import tasks_encode  # noqa: E402


class FakeCursor:
    def __init__(self, image_ids=(), fail_on=None):
        self.image_ids = set(image_ids)
        self.fail_on = fail_on
        self.executed = []
        self._row = None

    def execute(self, sql, params=()):
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("boom")
        self.executed.append((sql, params))
        if sql.startswith("SELECT 1 FROM project_images"):
            self._row = (1,) if params[0] in self.image_ids else None

    def fetchone(self):
        return self._row

    def close(self):
        pass


class FakeConn:
    def __init__(self, cur):
        self.cur, self.commits, self.rollbacks = cur, 0, 0

    def cursor(self):
        return self.cur

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _patch_conn(monkeypatch, cur):
    conn = FakeConn(cur)
    released = []
    monkeypatch.setattr(mei_store, "get_db_conn", lambda: conn)
    monkeypatch.setattr(mei_store, "release_db_conn", released.append)
    return conn, released


def _tables(cur):
    return [sql.split("INTO ")[1].split(" ")[0] for sql, _ in cur.executed if sql.startswith("INSERT")]


KW = dict(name="p.mei", xml_content="<mei/>", image_name="p.jpg", image_id="img1",
          stave_source="glyph_estimate", logs=["a", "b"])


def test_no_project_is_a_noop(monkeypatch):
    called = []
    monkeypatch.setattr(mei_store, "get_db_conn", lambda: called.append(1))
    assert mei_store.store_encoded_mei(None, **KW) is None
    assert called == []


def test_writes_mei_logs_and_activity_in_one_commit(monkeypatch):
    cur = FakeCursor(image_ids={"img1"})
    conn, released = _patch_conn(monkeypatch, cur)
    mei_id = mei_store.store_encoded_mei(7, **KW)
    assert mei_id and len(mei_id) == 32
    assert _tables(cur) == ["mei_files", "project_logs", "activity_log"]
    mei_params = cur.executed[1][1]
    assert mei_params == (mei_id, 7, "p.mei", "<mei/>", "p.jpg", "glyph_estimate", "img1")
    assert cur.executed[2][1] == (7, "encoding", "a\nb")
    assert cur.executed[3][1] == (7, "mei_produced", "p.mei")
    assert (conn.commits, conn.rollbacks, released) == (1, 0, [conn])


def test_no_logs_means_no_project_logs_row(monkeypatch):
    cur = FakeCursor(image_ids={"img1"})
    _patch_conn(monkeypatch, cur)
    mei_store.store_encoded_mei(7, **{**KW, "logs": []})
    assert _tables(cur) == ["mei_files", "activity_log"]


def test_foreign_image_id_is_dropped_not_fatal(monkeypatch):
    cur = FakeCursor(image_ids=set())
    _patch_conn(monkeypatch, cur)
    warnings = []
    assert mei_store.store_encoded_mei(7, **KW, warn=warnings.append)
    mei_params = next(p for s, p in cur.executed if "INTO mei_files" in s)
    assert mei_params[-1] is None
    assert len(warnings) == 1 and "img1" in warnings[0]


def test_db_failure_returns_none_and_rolls_back(monkeypatch):
    cur = FakeCursor(image_ids={"img1"}, fail_on="INTO activity_log")
    conn, released = _patch_conn(monkeypatch, cur)
    warnings = []
    assert mei_store.store_encoded_mei(7, **KW, warn=warnings.append) is None
    assert (conn.commits, conn.rollbacks, released) == (0, 1, [conn])
    assert "could not save the MEI" in warnings[0]


def test_unreachable_db_returns_none(monkeypatch):
    def _down():
        raise ConnectionError("pool exhausted")
    monkeypatch.setattr(mei_store, "get_db_conn", _down)
    assert mei_store.store_encoded_mei(7, **KW) is None


# --- _encode_one ---------------------------------------------------------

GAMERA_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<gamera-database version="2.0"><glyphs>
""" + b"".join(
    f'<glyph ulx="{100 + 60 * i}" uly="200" nrows="20" ncols="20">'
    f'<ids state="MANUAL"><id name="neume.punctum" confidence="1.0"/></ids></glyph>\n'.encode()
    for i in range(6)
) + b"</glyphs></gamera-database>"


def _run_encode_one(monkeypatch, store_returns):
    calls, events = [], []

    def fake_store(project_id, **kw):
        calls.append((project_id, kw))
        return store_returns

    monkeypatch.setattr(tasks_encode, "store_encoded_mei", fake_store)
    monkeypatch.setattr(tasks_encode, "store_ic_xml", lambda *a, **k: True)
    monkeypatch.setattr(tasks_encode, "_fetch_original_bytes", lambda *a, **k: None)
    monkeypatch.setattr(tasks_encode, "_resolve_hints",
                        lambda *a, **k: (None, None, "glyph_estimate", None))
    session_id, result = tasks_encode._encode_one(
        events.append, GAMERA_XML, "page.xml", None, "page.jpg",
        7, "page.jpg", None, None, item=1, include_name_fields=True,
        allow_synthetic_lines=True, image_id="img1", total=3,
    )
    return calls, events, result


def test_encode_one_files_the_mei_once_and_reports_its_id(monkeypatch):
    calls, events, result = _run_encode_one(monkeypatch, "m" * 32)
    assert len(calls) == 1
    project_id, kw = calls[0]
    assert project_id == 7
    assert kw["name"] == "page.mei" and kw["image_name"] == "page.jpg" and kw["image_id"] == "img1"
    assert kw["xml_content"].lstrip().startswith("<?xml") and "<mei" in kw["xml_content"]
    # Same lines, same "[item+1/total] " prefix the browser's add_mei call sent.
    assert kw["logs"] and all(line.startswith("[2/3] ") for line in kw["logs"])
    assert any("parsing GameraXML: page.xml" in line for line in kw["logs"])
    result_events = [e for e in events if e["type"] == "result"]
    assert len(result_events) == 1 and result_events[0]["mei_id"] == "m" * 32
    assert result["mei_id"] == "m" * 32


def test_encode_one_omits_mei_id_when_nothing_was_written(monkeypatch):
    calls, events, result = _run_encode_one(monkeypatch, None)
    assert len(calls) == 1
    assert "mei_id" not in result
    assert "mei_id" not in next(e for e in events if e["type"] == "result")


# --- add_mei idempotency against a pre-server-save frontend ----------------

class LatestRowCursor:
    """Answers latest_identical_mei's single SELECT from a fixed latest row."""

    def __init__(self, latest):
        self.latest, self.executed = latest, []

    def execute(self, sql, params=()):
        self.executed.append((sql, params))

    def fetchone(self):
        if self.latest is None:
            return None
        mei_id, xml = self.latest
        return (mei_id, xml == self.executed[-1][1][0])


def test_identical_latest_revision_is_reused():
    cur = LatestRowCursor(("abc", "<mei/>"))
    assert mei_store.latest_identical_mei(cur, 7, image_id="img1", image_name="p.jpg",
                                          xml_content="<mei/>") == "abc"
    sql, params = cur.executed[0]
    assert "image_id=%s" in sql and params == ("<mei/>", 7, "img1")


def test_different_latest_revision_is_not_reused():
    cur = LatestRowCursor(("abc", "<mei>corrected</mei>"))
    assert mei_store.latest_identical_mei(cur, 7, image_id="img1", image_name=None,
                                          xml_content="<mei/>") is None


def test_page_without_id_matches_by_name_among_idless_rows():
    cur = LatestRowCursor(("abc", "<mei/>"))
    assert mei_store.latest_identical_mei(cur, 7, image_id=None, image_name="p.jpg",
                                          xml_content="<mei/>") == "abc"
    sql, params = cur.executed[0]
    assert "image_id IS NULL AND image_name=%s" in sql and params == ("<mei/>", 7, "p.jpg")


def test_no_page_key_or_no_rows_means_insert():
    assert mei_store.latest_identical_mei(LatestRowCursor(("abc", "<mei/>")), 7, image_id=None,
                                          image_name=None, xml_content="<mei/>") is None
    assert mei_store.latest_identical_mei(LatestRowCursor(None), 7, image_id="img1",
                                          image_name=None, xml_content="<mei/>") is None
