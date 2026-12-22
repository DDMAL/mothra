import io
import time
from PIL import Image
import base64
import json
import mimetypes
import shutil
import sys
import tempfile
import uuid as _uuid
from pathlib import Path
from typing import Optional

from celery_app import celery_app
from job_store import publish_event, fetch_upload, drop_upload, session_put, check_cancelled, JobCancelled
from auth_api import get_db_conn, release_db_conn, get_latest_text_alignment
from encode_to_mei import (
    parse_gamera_xml, assign_glyphs_to_staves, estimate_staves_from_glyphs,
    parse_yolo_stave_hints, build_mei, build_neon_manifest, validate_mei,
    image_dimensions, scale_facsimile, trace_stave_zone_parity,
)
import staffline_adapter
import pitch_stage
from ic_xml_store import store_ic_xml
from mei_store import store_encoded_mei
from perf_log import stage_timer

def _fetch_original_bytes(
    project_id: Optional[int], image_name: Optional[str], image_id: Optional[str] = None,
) -> Optional[bytes]:
    """Looks up the original (pre-resize) image bytes for (project_id,
    image_name), if the image was resized at upload time. Returns None if it
    never was, or project_id/image_name are missing.

    mothra#241: prefers image_id when given -- image_name alone is not
    unique within a project once duplicate-named uploads are allowed."""
    if not project_id or not (image_id or image_name):
        return None
    con = get_db_conn()
    try:
        cur = con.cursor()
        if image_id:
            cur.execute(
                "SELECT original_data FROM project_images WHERE project_id=%s AND id=%s",
                (project_id, image_id),
            )
        else:
            cur.execute(
                "SELECT original_data FROM project_images WHERE project_id=%s AND name=%s",
                (project_id, image_name),
            )
        row = cur.fetchone()
        cur.close()
        return bytes(row[0]) if row and row[0] is not None else None
    finally:
        release_db_conn(con)

def _resolve_hints(
    project_id: Optional[int], image_name: Optional[str], page_w, page_h, ev=None,
    image_id: Optional[str] = None,
):
    """Looks up saved text-alignment + stave annotations for one image.
    Falls back to None/[]/None on any lookup failure or missing
    project_id/image_name, mirroring the try/except-pass behavior of the
    original inline generator code.

    Stave hints are resolved through a 3-tier fallback (this function only
    implements the first two; estimate_staves_from_glyphs is tier 3, applied
    by the caller when yolo_stave_hints is empty): the rich, per-line
    staffline_detections data (tier 1, when a project has it) wins over the
    coarser yolo_txt-geometry heuristic in parse_yolo_stave_hints (tier 2,
    today's only source, still the fallback for projects/images that predate
    this feature or whose staffline detection failed/was skipped).

    Tier 1 is deliberately scoped to the image's CURRENT annotation, not
    just "the newest succeeded staffline_detections row" -- staffline_detections
    accumulates forever (never overwritten, unlike annotations' delete-then-
    insert on re-predict; see documentation_allons-y/STAFFLINE_INTEGRATION_FOLLOWUPS.md),
    so a project that's been re-annotated/re-predicted since its last
    staffline detection would otherwise still match on created_at DESC and
    silently encode against geometrically stale stave data. Same class of
    staleness inference_api.py's _load_image_and_yolo_for_detection() already
    guards against for the interpolate-preview/confirm routes (there, by
    re-resolving the current annotation via image_id); here the equivalent
    guard is: look up the current annotation_id (and its image_id, reused
    below for the text_alignment lookup too) for this image first, then
    require tier 1's staffline_detections row to match it. mothra#241: the
    caller now passes its own image_id when it has one (the batch
    IC->encode path does; the ad-hoc single-image encode-upload path
    doesn't), which is preferred over image_name for this first lookup --
    image_name alone is not unique within a project once duplicate-named
    uploads are allowed.

    Returns (text_alignment, stave_hints, stave_source, jsomr_records). The
    last element is tier 1's raw per-line records when tier 1 was accepted,
    and [] otherwise -- pitch_stage.py reads the fitted centerlines
    staves_from_jsomr() reduces to one y per line (see accepted_jsomr below).

    ev, if given, is _encode_one's own event-publishing closure -- used here
    only to emit [trace] lines confirming staves_from_jsomr()'s input/output
    record counts (and whether any stave fell back to its centerline-derived
    bbox instead of a real detected one), so a silent drop between the
    stored JSOMR and the StaveBbox list handed to build_mei() is directly
    visible in the job log, not just inferred from code review."""
    text_alignment = None
    yolo_stave_hints = []
    stave_source = None
    # The tier-1 JSOMR records themselves, returned alongside the StaveBbox
    # list they were reduced to: pitch_stage.py wants the per-line curve fits
    # (a note's step read against the fitted line at that note's own x), which
    # staves_from_jsomr() flattens away to one y per line per stave. Only ever
    # populated on the accepted tier-1 path -- a frame-mismatch rejection must
    # not leak geometrically-wrong lines to pitch finding either.
    accepted_jsomr: list[dict] = []
    if project_id and (image_id or image_name):
        con = get_db_conn()
        try:
            cur = con.cursor()
            current_annotation_id = None
            current_yolo_txt = None
            current_image_id = None
            try:
                if image_id:
                    # CodeRabbit: every annotations row has always had a
                    # non-null image_id (write_annotation() requires it, and
                    # this column predates any migration on this table) --
                    # this OR clause is defensive insurance against a
                    # hypothetical legacy NULL-image_id row rather than a
                    # known real gap, so an exact id match is still always
                    # preferred and this can't resolve to a DIFFERENT
                    # same-named image's row.
                    cur.execute(
                        "SELECT id, yolo_txt, image_id FROM annotations"
                        " WHERE project_id = %s AND (image_id = %s OR (image_id IS NULL AND image_name = %s))"
                        " ORDER BY created_at DESC LIMIT 1",
                        (project_id, image_id, image_name),
                    )
                else:
                    cur.execute(
                        "SELECT id, yolo_txt, image_id FROM annotations WHERE image_name = %s AND project_id = %s "
                        "ORDER BY created_at DESC LIMIT 1",
                        (image_name, project_id),
                    )
                row = cur.fetchone()
                if row:
                    current_annotation_id, current_yolo_txt, current_image_id = row
            except Exception as e:  # noqa: BLE001 - best-effort enrichment lookup;
                # any DB failure here just means "no current annotation to
                # disambiguate against," not a reason to fail the whole
                # encode -- but it's logged, not silently dropped, so a
                # real/recurring failure is still visible in the job log.
                print(f"[resolve-hints] {image_name}: current-annotation lookup failed: {e!r}", file=sys.stderr)
            try:
                # Same disambiguation this function already applies to
                # staffline_detections below (image_name alone isn't unique
                # within a project -- see get_latest_text_alignment's
                # docstring): prefer the current annotation's image_id when
                # we have one, so a same-named-but-different image can't
                # hand back the wrong syllable alignment.
                text_alignment = get_latest_text_alignment(cur, project_id, image_name, current_image_id)
            except Exception as e:  # noqa: BLE001 - a real DB failure here just
                # means "no text alignment this time" for this call site --
                # get_latest_text_alignment itself already rolled back
                # before re-raising, so this is a safe, logged fallback
                # rather than a silent one.
                print(f"[resolve-hints] {image_name}: text-alignment lookup failed: {e!r}", file=sys.stderr)
            if current_annotation_id is not None:
                try:
                    cur.execute(
                        "SELECT jsomr_json, settings_json FROM staffline_detections WHERE image_name=%s AND project_id=%s"
                        " AND status='succeeded' AND annotation_id=%s ORDER BY created_at DESC, id DESC LIMIT 1",
                        (image_name, project_id, current_annotation_id),
                    )
                    row = cur.fetchone()
                    if row and row[0]:
                        jsomr_records = row[0] if isinstance(row[0], list) else json.loads(row[0])
                        settings = row[1] if isinstance(row[1], dict) else (json.loads(row[1]) if row[1] else {})
                        # SF-7 fix: tier-1 JSOMR pixel coordinates are in the
                        # PREDICT-TIME image's frame, but page_w/page_h here
                        # come from a separate ENCODE-TIME upload -- these can
                        # be different resolutions of the same page (or, more
                        # rarely, an actually different image). Compare
                        # against the predict-time dimensions recorded
                        # alongside this row (added by staffline_stage.py;
                        # absent on rows written before this fix, which fall
                        # through to the pre-existing unchanged behavior).
                        predict_w = settings.get("predict_image_width")
                        predict_h = settings.get("predict_image_height")
                        frame_ok = True
                        if predict_w and predict_h and page_w and page_h:
                            if predict_w == page_w and predict_h == page_h:
                                pass  # exact match, most common case -- no scaling needed
                            else:
                                predict_aspect = predict_w / predict_h
                                encode_aspect = page_w / page_h
                                aspect_delta = abs(predict_aspect - encode_aspect) / encode_aspect
                                if aspect_delta <= staffline_adapter.ASPECT_RATIO_TOLERANCE:
                                    scale_x, scale_y = page_w / predict_w, page_h / predict_h
                                    jsomr_records = staffline_adapter.scale_jsomr_records(jsomr_records, scale_x, scale_y)
                                    print(
                                        f"[resolve-hints] {image_name}: tier-1 JSOMR was computed at "
                                        f"{predict_w}x{predict_h}px, encode-time image is {page_w}x{page_h}px -- "
                                        f"scaled by ({scale_x:.4f}, {scale_y:.4f})", file=sys.stderr,
                                    )
                                else:
                                    frame_ok = False
                                    print(
                                        f"[resolve-hints] {image_name}: tier-1 JSOMR frame mismatch -- predict-time "
                                        f"{predict_w}x{predict_h}px vs encode-time {page_w}x{page_h}px "
                                        f"(aspect delta {aspect_delta:.3f} exceeds tolerance) -- rejecting tier 1,"
                                        f" falling through to tier 2", file=sys.stderr,
                                    )
                        if frame_ok:
                            converted_staves = staffline_adapter.staves_from_jsomr(jsomr_records)
                            if converted_staves:
                                accepted_jsomr = jsomr_records
                                yolo_stave_hints = converted_staves
                                stave_source = "staffline_detection"
                            if ev:
                                ev({"type": "log", "message":
                                    f"[trace] {image_name}: staves_from_jsomr: {len(jsomr_records)} JSOMR record(s) in"
                                    f" -> {len(yolo_stave_hints)} stave(s) out"})
                except Exception as e:  # noqa: BLE001 - SF-7 fix: was a bare
                    # `except: pass`, unlike this function's two other lookups
                    # above -- any tier-1 failure (malformed JSOMR, a
                    # staves_from_jsomr crash, etc.) now falls through to
                    # tier 2 exactly as before, but is logged instead of
                    # silently swallowed.
                    print(f"[resolve-hints] {image_name}: staffline-detection lookup failed: {e!r}", file=sys.stderr)
            if not yolo_stave_hints and current_yolo_txt:
                yolo_stave_hints = parse_yolo_stave_hints(current_yolo_txt, page_w, page_h)
                if yolo_stave_hints:
                    stave_source = "yolo_annotation"
            cur.close()
        finally:
            release_db_conn(con)
    return text_alignment, yolo_stave_hints, stave_source, accepted_jsomr

def _encode_one(publish, xml_bytes, xml_filename, image_bytes, image_filename,
                project_id, image_name, clef_shape, clef_line, item=None,
                include_name_fields=False, allow_synthetic_lines=False,
                notation_type=None, image_id=None, total=None):
    """Runs the checking/validating/processing pipeline for one XML+image
    pair, publishing the same event sequence the old synchronous generator
    yielded. Returns (session_id, result_payload).

    mothra#241: image_id (project_images.id), when the caller has one, is
    preferred over image_name for hint resolution and is echoed back in the
    result payload and stored on the resulting mei_files row --
    image_name alone is not unique within a project once duplicate-named
    uploads are allowed.

    When the job has a project, the MEI is also filed in ``mei_files`` here
    (``mei_store.store_encoded_mei``) and the ``result`` event carries its
    ``mei_id`` -- see mei_store.py for why that moved off the browser. The
    rows match what the frontend's ``add_mei`` call used to send, logs
    included: every "log" line this item emitted, prefixed ``[item+1/total] ``
    in a batch exactly as ProcessingPage.tsx prefixes them.
    ``total`` is the batch size, for that prefix."""
    log_prefix = f"[{item + 1}/{total if total is not None else '?'}] " if item is not None else ""
    item_logs: list[str] = []

    def ev(obj):
        if obj.get("type") == "log":
            item_logs.append(f"{log_prefix}{obj.get('message')}")
        if item is not None:
            obj = {**obj, "item": item}
        publish(obj)

    tmp_dir = Path(tempfile.mkdtemp())
    session_id = _uuid.uuid4().hex[:8]
    try:
        ev({"type": "stage", "name": "checking"})
        xml_path = tmp_dir / "uploaded.xml"
        xml_path.write_bytes(xml_bytes)
        ev({"type": "log", "message": f"parsing GameraXML: {xml_filename}"})
        with stage_timer(ev, "parse-gamera-xml", file=xml_filename) as parse_t:
            glyphs = parse_gamera_xml(xml_path)
            parse_t.note(glyphs=len(glyphs))
        ev({"type": "log", "message": f" {len(glyphs)} glyphs loaded"})
        # File the encoder's own input as a project artefact, from here
        # rather than from the IC export bridge: this is the one point every
        # path into encoding passes through (interactive IC, auto-classified
        # IC, and the step-3 XML upload), and the glyph count is the parse's
        # own rather than a guess. Written before the rest of the pipeline
        # can fail, so a failed encode still leaves its input inspectable.
        with stage_timer(ev, "store-classifier-xml", bytes=len(xml_bytes)):
            stored_ic_xml = store_ic_xml(project_id, image_id, image_name or image_filename,
                                         xml_bytes, glyph_count=len(glyphs))
        if stored_ic_xml:
            ev({"type": "log", "message": " saved classifier XML to generated files"})
        elif project_id:
            ev({"type": "log", "message":
                " [warn] could not save the classifier XML to generated files"})

        page_w = page_h = 0
        image_data_uri = None
        if image_bytes:
            dims = image_dimensions(image_bytes[:65536])
            if dims:
                page_w, page_h = dims
                ev({"type": "log", "message": f"page size: {page_w}x{page_h}px (from {image_filename})"})
            else:
                ev({"type": "log", "message": f"warning: could not read dimensions from {image_filename}"})
            mime = mimetypes.guess_type(image_filename or "")[0] or "image/jpeg"
            image_data_uri = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        if not (page_w and page_h):
            page_w = max((g.lrx for g in glyphs), default=800) + 10
            page_h = max((g.lry for g in glyphs), default=1200) + 10
            ev({"type": "log", "message": f"page size: {page_w}x{page_h}px (estimated)"})
        ev({"type": "stage_done", "name": "checking"})

        ev({"type": "stage", "name": "validating"})
        with stage_timer(ev, "resolve-hints", image=image_name) as hints_t:
            text_alignment, yolo_stave_hints, stave_source, jsomr_records = _resolve_hints(
                project_id, image_name, page_w, page_h, ev=ev, image_id=image_id,
            )
            hints_t.note(source=stave_source)
        if text_alignment:
            ev({"type": "log", "message": f" {len(text_alignment.get('syl_boxes', []))} syllable(s) from text-finding"})
        if yolo_stave_hints:
            staves = yolo_stave_hints
            label = "staffline detection" if stave_source == "staffline_detection" else "YOLO annotations"
            ev({"type": "log", "message": f" {len(staves)} stave(s) from {label}"})
        else:
            staves, stave_source = estimate_staves_from_glyphs(
                glyphs, page_w, page_h, allow_synthetic_lines=allow_synthetic_lines,
            )
            if stave_source == "placeholder_no_glyphs":
                ev({"type": "log", "message":
                    " [warn] no glyphs at all -- stave geometry is a full-page placeholder, not a real detection"})
            elif stave_source == "glyph_estimate_unresolved_lines":
                ev({"type": "log", "message":
                    f" [warn] estimated {len(staves)} stave(s) from glyph positions, but too few real staff-line"
                    " glyphs to resolve pitch -- notes on these staves default to unresolved pitch (a3)."
                    " Pass allow_synthetic_lines to fabricate plausible-looking lines instead."})
            else:
                ev({"type": "log", "message": f" estimated {len(staves)} stave(s) from glyph positions"})
        n_input_staves = len(staves)
        glyphs_by_stave, staves = assign_glyphs_to_staves(
            glyphs, staves, page_w, page_h, allow_synthetic_lines=allow_synthetic_lines,
        )
        if len(staves) > n_input_staves:
            ev({"type": "log", "message":
                f" recovered {len(staves) - n_input_staves} stave(s) the detector missed"})
        assigned = sum(len(v) for k, v in glyphs_by_stave.items() if k >= 0)
        ev({"type": "log", "message": f" {assigned} glyphs assigned to stave"})
        ev({"type": "stage_done", "name": "validating"})

        ev({"type": "stage", "name": "processing"})
        # Real pitch finding (algorithm #1 of the pitch-finding/ submodule),
        # run against the FINAL stave list -- assign_glyphs_to_staves() can
        # append recovered rows above, and a glyph on one of those should be
        # pitched against the same lines its zone is built from. Returns
        # advisory per-glyph tables; build_mei falls back to its own geometric
        # placeholder for anything left unresolved, so this never gates the
        # encode. See pitch_stage.run_pitch_finding's docstring.
        with stage_timer(ev, "pitch-finding", glyphs=len(glyphs), staves=len(staves)):
            pitch = pitch_stage.run_pitch_finding(
                glyphs, staves, jsomr_records, image_bytes,
                notation_type=notation_type or "square", tmp_dir=tmp_dir,
            )
        for line in pitch.log_lines:
            ev({"type": "log", "message": line})
        stem = Path(image_filename).stem if image_filename else Path(xml_filename).stem
        image_ref = Path(image_filename) if image_filename else Path("")
        with stage_timer(ev, "build-mei", staves=len(staves)):
            mei_bytes_out = build_mei(
                glyphs_by_stave, staves, image_ref, page_w, page_h, stem,
                clef_shape=clef_shape or "C",
                clef_line=clef_line or 3,
                notation_type=notation_type or "square",
                text_alignment=text_alignment,
                n_detected_staves=n_input_staves,
                pitch_map=pitch.pitches_by_glyph,
                clef_line_map=pitch.clef_lines_by_glyph,
            )
        for msg in trace_stave_zone_parity(staves, mei_bytes_out):
            ev({"type": "log", "message": msg})
        original_bytes = _fetch_original_bytes(project_id, image_name, image_id=image_id)
        if original_bytes and page_w:
            try:
                orig_w, _orig_h = Image.open(io.BytesIO(original_bytes)).size
            except Exception as e:
                ev({"type": "log", "message": f"[warn] could not decode original image, keeping unscaled facsimile: {e}"})
            else:
                mei_bytes_out = scale_facsimile(mei_bytes_out, orig_w / page_w)
                ev({"type": "log", "message": f"rescaled facsimile to original image size ({orig_w}px wide)"})

        validation_warnings = validate_mei(mei_bytes_out)
        for w in validation_warnings:
            ev({"type": "log", "message": f"[warn] {w}"})
        ev({"type": "log", "message": "MEI built successfully" if not validation_warnings else "MEI built with warnings"})
        mei_b64 = base64.b64encode(mei_bytes_out).decode()
        with stage_timer(ev, "manifest+session-write", mei_bytes=len(mei_bytes_out)):
            manifest = build_neon_manifest(mei_bytes_out, image_data_uri or str(image_ref), stem) if image_data_uri else None
            session_put(session_id, mei_bytes_out, stem, manifest, project_id=project_id)
        with stage_timer(ev, "mei-file-write"):
            mei_id = store_encoded_mei(
                project_id, name=f"{stem}.mei",
                xml_content=mei_bytes_out.decode("utf-8", "replace"),
                image_name=image_name or image_filename, image_id=image_id,
                stave_source=stave_source,
                # Everything logged so far for this item. This write's own
                # [timing] line is published when the block exits, so it is
                # in the job stream but not in the stored log.
                logs=list(item_logs),
                warn=lambda m: ev({"type": "log", "message": m}),
            )

        result = {"session_id": session_id, "mei_base64": mei_b64, "manifest": manifest, "stave_source": stave_source}
        if mei_id:
            result["mei_id"] = mei_id
        if include_name_fields:
            result["image_name"] = image_filename
            result["image_id"] = image_id
            result["stem"] = stem
        ev({"type": "result", **result})
        ev({"type": "stage_done", "name": "processing"})
        return session_id, result
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

@celery_app.task(name="encode.upload")
def run_encode_upload_task(job_id, xml_upload_id, xml_filename, image_upload_id,
                           image_filename, project_id, image_name, clef_shape, clef_line,
                           allow_synthetic_lines=False, notation_type=None):
    def publish(obj):
        publish_event(job_id, obj)

    xml_bytes = fetch_upload(xml_upload_id)
    image_bytes = fetch_upload(image_upload_id) if image_upload_id else None
    try:
        _encode_one(publish, xml_bytes, xml_filename, image_bytes, image_filename,
                    project_id, image_name, clef_shape, clef_line, include_name_fields=False,
                    allow_synthetic_lines=allow_synthetic_lines, notation_type=notation_type)
        publish({"type": "done"})
        drop_upload(xml_upload_id)
        if image_upload_id:
            drop_upload(image_upload_id)
    except Exception as e:
        publish({"type": "error", "message": str(e)})
        # leave the upload rows in place so a retry can still fetch them

@celery_app.task(name="encode.batch")
def run_encode_batch_task(job_id, items, project_id, clef_shape, clef_line,
                           allow_synthetic_lines=False, notation_type=None):
    def publish(obj):
        publish_event(job_id, obj)

    succeeded, failed = [], []
    batch_t0 = time.perf_counter()
    for i, item in enumerate(items):
        check_cancelled(job_id)
        publish({"type": "item_start", "item": i, "total": len(items),
                 "name": item["image_filename"] or item["xml_filename"]})
        item_t0 = time.perf_counter()
        with stage_timer(publish, "fetch-staged-uploads", item=i):
            xml_bytes = fetch_upload(item["xml_upload_id"])
            image_bytes = fetch_upload(item["image_upload_id"])
        try:
            session_id, _ = _encode_one(
                publish, xml_bytes, item["xml_filename"], image_bytes, item["image_filename"],
                project_id, item["image_name"], clef_shape, clef_line,
                item=i, include_name_fields=True, allow_synthetic_lines=allow_synthetic_lines,
                notation_type=notation_type, image_id=item.get("image_id"), total=len(items),
            )
            succeeded.append({"item": i, "session_id": session_id,
                               "name": item["image_filename"] or item["xml_filename"]})
            publish({"type": "log", "message":
                     f"[timing] encode item total: {time.perf_counter() - item_t0:.2f}s"
                     f" (name={item['image_filename'] or item['xml_filename']})"})
            publish({"type": "item_done", "item": i, "session_id": session_id})
            drop_upload(item["xml_upload_id"])
            drop_upload(item["image_upload_id"])
        except JobCancelled:
            return
        except Exception as e:
            failed.append({"item": i, "name": item["image_filename"] or item["xml_filename"], "message": str(e)})
            publish({"type": "item_error", "item": i,
                     "name": item["image_filename"] or item["xml_filename"], "message": str(e)})
    publish({"type": "log", "message":
             f"[timing] encode batch total: {time.perf_counter() - batch_t0:.2f}s"
             f" ({len(items)} item(s))"})
    if failed and not succeeded:
        # Every item failed, so none of them had its staged upload dropped —
        # the whole batch can safely be replayed as-is. Surface this as a real
        # job failure (jobs.status='failed' via publish_event) instead of
        # "done" with an empty succeeded list, so POST /jobs/{id}/retry
        # actually applies. A *partial* failure deliberately stays "done":
        # succeeded items already had their uploads dropped, so retrying the
        # whole item list would spuriously fail them again on a re-run.
        publish({"type": "error", "message": f"all {len(items)} item(s) failed", "failed": failed})
        return
    publish({"type": "done", "total": len(items), "succeeded": succeeded, "failed": failed})