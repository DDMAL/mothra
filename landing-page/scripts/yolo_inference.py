import json
import uuid as _uuid
from typing import Optional

from medieval_models import resolve_medieval_model_paths, TEXT_MUSIC_CLASS_MAP, STAVE_CLASS_MAP
from models_api import get_model_file_path

CATEGORY_TO_SLOT = {"text": 0, "music": 1, "staves": 2}

# SF-1 fix (primary cause of #213): the stave-class YOLO pass needs its own
# default, decoupled from the shared/text-music confidence_threshold (0.5).
# staff-finding's own standalone CLI (detect_stafflines.py --conf) and its
# internal derivation comments (run_page.py's DEFAULT_FALLBACK_CONF) both
# anchor to 0.25 as the proven default for stave-class boxes -- landing was
# running at 2x that, which the 2026-08-10 parity harness measured as
# catastrophic (MS234_64 collapsed from 8 staves/mode 4 to 1 stave/mode 9 at
# conf 0.5; see ALPHA_TRANSITION_PLAN.md's SF-1 row). This is deliberately its
# own constant, not derived from confidence_threshold, so a caller setting a
# custom shared confidence_threshold doesn't unintentionally drag the stave
# pass back toward a value never validated for that class.
DEFAULT_STAVE_CONFIDENCE = 0.25

# Per-image box cap, passed explicitly on every model call. Ultralytics'
# own default moved 300 -> 1000 in 8.4.228, so leaving it implicit made the
# cap depend on whichever version an image build happened to resolve: dense
# pages (GentAnt1475_0017: 559 text/music boxes uncapped) were silently
# truncated to exactly 300 on 8.4.226 images and not on newer ones. 1000 is
# the current upstream default and leaves headroom over the densest page
# measured; it bounds NMS output only, so it costs nothing on sparse pages.
MAX_DETECTIONS = 1000


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def resolve_device(requested: Optional[str]) -> str:
    """Pick the effective inference device: use the GPU whenever one exists,
    otherwise CPU (per the deployment's 'use GPU if present, else CPU' rule).

    An explicit CUDA index (e.g. "cuda:1" / "1") is honored when a GPU is
    available; anything else (including "auto"/"cpu"/None) resolves to "cuda"
    when available. With no GPU (CPU nodes, local compose) it always returns
    "cpu", so CPU deployments keep working unchanged.
    """
    if _cuda_available():
        req = (requested or "").strip().lower()
        if req.startswith("cuda") or req.isdigit():
            return requested
        return "cuda"
    return "cpu"


def describe_device(device: str) -> str:
    """Human-readable form of an already-resolved device, for the job log.

    Until this existed there was NO way to tell, from the UI or from a
    downloaded job log, whether inference had run on the GPU or silently
    fallen back to CPU -- resolve_device() picks the device from
    torch.cuda.is_available() and reports nothing, so a worker that had
    lost its CUDA device (a MIG instance the NVIDIA runtime failed to
    inject, a CPU-only node, a torch build without CUDA) looked identical
    to a healthy one apart from being many times slower. That is exactly
    the question a "why is this slow?" investigation starts with.

    Best-effort by design: the device name is a nicety, so every failure
    path here degrades to the bare device string rather than raising into
    a caller whose only job was to load a model.
    """
    if not str(device).startswith("cuda"):
        return str(device)
    try:
        import torch
        idx = 0
        _, _, suffix = str(device).partition(":")
        if suffix.isdigit():
            idx = int(suffix)
        return f"{device} ({torch.cuda.get_device_name(idx)})"
    except Exception:
        return str(device)


def to_bgr(arr):
    """Ultralytics treats a raw array input as already BGR (matching what its own
    file-path loader produces via cv2). Every image array in this codebase is
    canonically RGB (PIL's default) by the time it reaches here -- convert right
    at this boundary, not upstream (see tasks_predict.py's paco-classifier decode
    and issue #200). Returns a view, not a copy -- safe without mutating the
    caller's array."""
    return arr[:, :, ::-1]

def _append_boxes(lines, inference, cls_map):
    if inference.boxes is None or not len(inference.boxes):
        return
    for box in inference.boxes:
        raw_cls = int(box.cls[0])
        cls = cls_map.get(raw_cls) if cls_map is not None else raw_cls
        if cls is None:
            continue
        x, y, w, h = box.xywhn[0].tolist()
        lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

class YoloModelSet:
    """A resolved YOLO model (or medieval pair) ready to run inference on
    one image at a time. Built by resolve_yolo_models(); shared by
    run_predict (single/grid) and batch_api.py's run_text_batch."""

    def __init__(self, medieval_models, class_maps, single_model, custom_cls_map,
                 tm_threshold, tm_device, st_threshold, st_device,
                 confidence_threshold, device,
                 stored_model_id, model_label, model_hash):
        self.medieval_models = medieval_models
        self.class_maps = class_maps
        self.single_model = single_model
        self.custom_cls_map = custom_cls_map
        self.tm_threshold = tm_threshold
        self.tm_device = tm_device
        self.st_threshold = st_threshold
        self.st_device = st_device
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.stored_model_id = stored_model_id
        self.model_label = model_label
        self.model_hash = model_hash

    def infer(self, img_arr) -> str:
        lines = []
        if self.medieval_models is not None:
            tm_model, st_model = self.medieval_models
            tm_map, st_map = self.class_maps
            _append_boxes(lines, tm_model(to_bgr(img_arr), conf=self.tm_threshold, device=self.tm_device, max_det=MAX_DETECTIONS, verbose=False)[0], tm_map)
            _append_boxes(lines, st_model(to_bgr(img_arr), conf=self.st_threshold, device=self.st_device, max_det=MAX_DETECTIONS, verbose=False)[0], st_map)
        else:
            _append_boxes(lines, self.single_model(to_bgr(img_arr), conf=self.confidence_threshold, device=self.device, max_det=MAX_DETECTIONS, verbose=False)[0], self.custom_cls_map)
        return "\n".join(lines)

    def infer_text_music(self, img_arr) -> str:
        """Medieval-preset-only: runs just the text/music model. Split out
        of infer() so tasks_predict.py can run this concurrently with a
        separately-sourced stave pass (see its own module notes)."""
        assert self.medieval_models is not None, "infer_text_music is medieval-preset-only"
        tm_model, _ = self.medieval_models
        tm_map, _ = self.class_maps
        lines = []
        _append_boxes(lines, tm_model(to_bgr(img_arr), conf=self.tm_threshold, device=self.tm_device, max_det=MAX_DETECTIONS, verbose=False)[0], tm_map)
        return "\n".join(lines)

    def infer_staves(self, img_arr) -> str:
        """Medieval-preset-only counterpart to infer_text_music — runs just
        the stave model, on whatever image array the caller passes (the raw
        page, or — see tasks_predict.py — the Paco-classifier's
        stafflines-only layer).
        """
        assert self.medieval_models is not None, "infer_staves is medieval-preset-only"
        _, st_model = self.medieval_models
        _, st_map = self.class_maps
        lines = []
        _append_boxes(lines, st_model(to_bgr(img_arr), conf=self.st_threshold, device=self.st_device, max_det=MAX_DETECTIONS, verbose=False)[0], st_map)
        return "\n".join(lines)

    def infer_staves_raw_boxes(self, img_arr, conf: float, iou: float, imgsz: int) -> list[dict]:
        """Medieval-preset-only: run the stave detector directly on `img_arr`
        (typically a small page crop, not the full page) at caller-chosen
        conf/iou/imgsz, returning raw crop-local pixel boxes plus each box's
        own confidence -- unlike infer_staves(), this bypasses the yolo-txt
        round trip and self.st_threshold entirely, since staffline_stage.py's
        fallback re-probe (_run_fallback_redetect_stage) needs per-box
        confidence values to rank candidates
        (fallback_redetect.validate_and_select_candidates), not a
        fixed-threshold yolo-txt line. Mirrors
        staff-finding/scripts/run_page.py's own run_fallback_redetect()
        model.predict(...) call exactly, so an equivalent standalone CLI run
        and this in-process path behave identically. (The one extra kwarg,
        max_det, pins what that CLI gets implicitly from ultralytics>=8.4.228;
        see MAX_DETECTIONS.)

        Returns one dict per surviving box: {"xyxy": (x0, y0, x1, y1),
        "confidence": float}, crop-local (same coordinate frame as img_arr)
        -- the caller converts to page-absolute using its own crop origin,
        exactly like it already does for the page's primary stave-class
        boxes.
        """
        assert self.medieval_models is not None, "infer_staves_raw_boxes is medieval-preset-only"
        _, st_model = self.medieval_models
        _, st_map = self.class_maps
        result = st_model.predict(
            source=to_bgr(img_arr), conf=conf, iou=iou, imgsz=imgsz, device=self.st_device, max_det=MAX_DETECTIONS, save=False, verbose=False,
        )[0]
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                if st_map.get(int(box.cls[0])) is None:
                    continue
                x0, y0, x1, y1 = box.xyxy[0].tolist()
                boxes.append({"xyxy": (x0, y0, x1, y1), "confidence": float(box.conf[0])})
        return boxes


def resolve_yolo_models(
        cur, project_id: int, model_preset: str, model_id: Optional[str],
        confidence_threshold: float, device: str,
        text_music_confidence_threshold: Optional[float], text_music_device: Optional[str],
        stave_confidence_threshold: Optional[float], stave_device: Optional[str],
) -> tuple["YoloModelSet", list[str]]:
    """Loads the requested YOLO model(s), returns a ready-to-use
    YoloModelSet plus human-readable log lines describing what loaded.
    Raises RuntimeError (medieval preset unavailable) or ValueError (custom
    model not found) - callers decide how to surface that as an SSE error.
    """
    # Raised as RuntimeError, not left as the bare ModuleNotFoundError: callers
    # (tasks_predict, batch_api) catch RuntimeError/ValueError and surface the
    # text as an SSE error, whereas an ImportError escapes those handlers and
    # kills the job with an opaque traceback instead of an actionable message.
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO inference needs the 'ultralytics' package, which isn't installed "
            "in this environment. Either install it "
            "(pip install -r landing-page/scripts/requirements.txt), or skip the "
            "predict step: set MOTHRA_SKIP_YOLO=1 in landing-page/scripts/.env and "
            "VITE_SKIP_PREDICT=1 in landing-page/.env.local, then restart the "
            "backend, the Celery worker, and the Vite dev server."
        ) from exc

    tm_threshold = text_music_confidence_threshold if text_music_confidence_threshold is not None else confidence_threshold
    st_threshold = stave_confidence_threshold if stave_confidence_threshold is not None else DEFAULT_STAVE_CONFIDENCE
    # Resolve to the GPU when one is present, else CPU (guards an explicit
    # cuda request on a CPU-only node from crashing ultralytics/torch).
    device = resolve_device(device)
    tm_device = resolve_device(text_music_device or device)
    st_device = resolve_device(stave_device or device)

    if model_preset == "medieval":
        tm_path, st_path = resolve_medieval_model_paths()
        model_set = YoloModelSet(
            medieval_models=(YOLO(tm_path), YOLO(st_path)),
            class_maps=(TEXT_MUSIC_CLASS_MAP, STAVE_CLASS_MAP),
            single_model=None, custom_cls_map=None,
            tm_threshold=tm_threshold, tm_device=tm_device,
            st_threshold=st_threshold, st_device=st_device,
            confidence_threshold=confidence_threshold, device=device,
            stored_model_id=model_preset,
            model_label="medieval manuscripts (text_music_detector_fulldata.pt + stave_detector_fulldata.pt)",
            model_hash=None,
        )
        return model_set, [
            "medieval manuscripts preset: loaded text/music + stave detectors",
            f"inference device: text/music={describe_device(tm_device)},"
            f" staves={describe_device(st_device)}",
        ]
    
    model_row = get_model_file_path(cur, project_id, model_id, "yolo")
    if not model_row:
        raise ValueError("Model file not found")
    file_path, model_name, class_map_json, file_hash = model_row
    custom_cls_map = None
    if class_map_json:
        raw_map = json.loads(class_map_json)
        custom_cls_map = {int(k): CATEGORY_TO_SLOT[v] for k, v in raw_map.items()}
    model_set = YoloModelSet(
        medieval_models=None, class_maps=None,
        single_model=YOLO(file_path), custom_cls_map=custom_cls_map,
        tm_threshold=tm_threshold, tm_device=tm_device,
        st_threshold=st_threshold, st_device=st_device,
        confidence_threshold=confidence_threshold, device=device,
        stored_model_id=model_id,
        model_label=f"custom: {model_name}", model_hash=file_hash,
    )
    return model_set, [
        f"Model loaded: {model_name}",
        f"inference device: {describe_device(device)}",
    ]

def write_annotation(cur, con, project_id: int, image_id: str, image_name: str,
                     yolo_txt: str, stored_model_id: str, model_label: str,
                     model_hash: Optional[str]) -> str:
    """Replaces this image's annotations row. Returns the new row's id."""
    cur.execute("DELETE FROM annotations WHERE project_id=%s AND image_id=%s", (project_id, image_id))
    ann_id = _uuid.uuid4().hex
    cur.execute(
        "INSERT INTO annotations (id, project_id, image_id, image_name, yolo_txt, model_id, model_label, model_hash)"
        " VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
        (ann_id, project_id, image_id, image_name, yolo_txt, stored_model_id, model_label, model_hash),
    )
    con.commit()
    return ann_id