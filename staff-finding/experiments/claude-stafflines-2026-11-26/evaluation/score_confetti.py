"""Score the heuristic staff-line pipeline (staff-finding/confetti) at line level against YOLO-format ground truth.

A GT line is found if a predicted line's mean y is within TOL * local GT line spacing of the GT centre and the
x-extents overlap by >= 0.3 of the narrower one. Greedy one-to-one matching. The heuristic has no confidences, so
only precision / recall / F1 are reported (no AP), pooled over pages. This is our own metric, not agreed with the lab.

Usage:
    python eval/score_confetti.py RUN_DIR [OUT.json] [--labels DIR]
RUN_DIR holds <stem>_lines.json from run_pipeline.py. DIR holds <stem>.txt label files
(YOLO "0 cx cy w h", normalised, one box per staff line); default eval/gt/labels (placeholder, see eval/gt/README.md).
Only pages that have a label file are scored; pages with labels but no _lines.json are listed as missing.

Env:
    TOL     matching tolerance in local line spacings (default 0.3)
    MIN_SP  px floor on the local spacing (default 0 = strict). 10 raises every method by ~0.1 F1 (our choice);
            use the same value for any comparison.
    DEDUP   px: merge GT boxes with |dy| < DEDUP and overlapping x (default 0 = off). No effect on our 31 pages.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run_dir")
ap.add_argument("out", nargs="?", default=None)
ap.add_argument("--labels", default=str(HERE / "gt" / "labels"))
args = ap.parse_args()

TOL = float(os.environ.get("TOL", 0.3))
MIN_SP = float(os.environ.get("MIN_SP", 0))
DEDUP = float(os.environ.get("DEDUP", 0))
run = Path(args.run_dir).expanduser()
labels = Path(args.labels).expanduser()
stems = sorted(p.stem for p in labels.glob("*.txt") if not p.name.startswith("._"))
if not stems:
    raise SystemExit(f"no label files in {labels} (see eval/gt/README.md, or pass --labels DIR)")


def load_gt(stem, W, H):
    a = np.loadtxt(labels / (stem + ".txt"), ndmin=2)
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    return np.stack([cx - w / 2, cx + w / 2, cy], 1)


def dedupe(gt):
    if DEDUP <= 0:
        return gt
    keep = []
    for g in gt[np.argsort(gt[:, 2])]:
        dup = False
        for k in keep:
            if abs(k[2] - g[2]) < DEDUP and min(k[1], g[1]) - max(k[0], g[0]) > 0:
                k[0], k[1] = min(k[0], g[0]), max(k[1], g[1])
                dup = True
                break
        if not dup:
            keep.append(g.copy())
    return np.array(keep)


def spacing(cy):
    s = np.sort(cy)
    out = np.empty(len(cy))
    for i, c in enumerate(cy):
        d = np.abs(s - c)
        d = d[d > 1e-6]
        out[i] = max(d.min() if len(d) else 1e9, MIN_SP)
    return out


def match(gt, sp, preds):
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(preds), bool)
    for i, (x0, x1, cy) in enumerate(preds):
        ov = np.minimum(x1, gt[:, 1]) - np.maximum(x0, gt[:, 0])
        ok = (ov >= 0.3 * np.minimum(x1 - x0, gt[:, 1] - gt[:, 0])) & (np.abs(gt[:, 2] - cy) <= TOL * sp) & ~used
        if ok.any():
            j = np.where(ok)[0][np.argmin(np.abs(gt[ok, 2] - cy))]
            used[j] = True
            tp[i] = True
    return tp


def prf(tp, npred, ngt):
    p = tp / npred if npred else 0.0
    r = tp / ngt if ngt else float("nan")
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


rows = []
for stem in stems:
    jf = run / f"{stem}_lines.json"
    if not jf.exists():
        rows.append(dict(stem=stem, status="missing"))
        continue
    d = json.load(open(jf))
    H, W = d["shape"]
    gt = dedupe(load_gt(stem, W, H))
    sp = spacing(gt[:, 2])
    unst = set(d.get("unstaved_line_ids", []))
    r = dict(stem=stem, status="ok", n_gt=len(gt))
    for tag, keep in (("all", lambda l: True), ("staved", lambda l: l["id"] not in unst)):
        preds = []
        for l in d["lines"]:
            if not keep(l) or not l["points"]:
                continue
            pts = np.array(l["points"], float)
            preds.append((pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].mean()))
        tp = int(match(gt, sp, preds).sum()) if preds else 0
        p, rc, f = prf(tp, len(preds), len(gt))
        r[tag] = dict(n_pred=len(preds), tp=tp, precision=p, recall=rc, f1=f)
    rows.append(r)

ok = [r for r in rows if r["status"] == "ok"]
summ = {}
for tag in ("all", "staved"):
    gt_n = sum(r["n_gt"] for r in ok)
    tp = sum(r[tag]["tp"] for r in ok)
    npd = sum(r[tag]["n_pred"] for r in ok)
    p, rc, f = prf(tp, npd, gt_n)
    f1s = [r[tag]["f1"] for r in ok]
    summ[tag] = dict(pages=len(ok), micro_precision=p, micro_recall=rc, micro_f1=f,
                     page_mean_f1=float(np.mean(f1s)), page_std_f1=float(np.std(f1s)))
out = dict(tol=TOL, min_sp=MIN_SP, dedup=DEDUP, summary=summ, pages=rows)
print(f"pages scored {len(ok)}/{len(rows)} (missing: {[r['stem'] for r in rows if r['status'] != 'ok']})")
for tag, s in summ.items():
    print(f"[{tag}] P {s['micro_precision']:.3f}  R {s['micro_recall']:.3f}  F1 {s['micro_f1']:.3f}  "
          f"(page-mean F1 {s['page_mean_f1']:.3f} +- {s['page_std_f1']:.3f})")
print("worst pages by F1 (all):")
for r in sorted(ok, key=lambda r: r["all"]["f1"])[:6]:
    a = r["all"]
    print(f"  {r['stem']:38s} gt {r['n_gt']:3d} pred {a['n_pred']:3d} P {a['precision']:.2f} R {a['recall']:.2f} F1 {a['f1']:.2f}")
if args.out:
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dest, "w"), indent=1)
    print("wrote", dest)
