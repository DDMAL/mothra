"""
Dotted-line-first preprocessing for staff-line layers.

Many layers (e.g. Paco output) draw staff lines as dashes/dots. The stock pipeline
then sees only short "confetti" and finds no anchors. This step finds runs of
regularly spaced, collinear dashes FIRST and joins each run into a continuous
stroke, writing a new layer that the unchanged pipeline (staff_finding.py ->
link_lines.py) can use.

Algorithm
  1. Connected components of the mask. Dash candidates = small components that are
     wide-ish and thin (height <= max_h_factor * median height).
  2. Chain candidates left -> right. Dash i may be followed by dash j when the gap
     is in [-overlap, max_gap], and |dy| <= y_tol + slope_tol * gap. Cheapest
     (gap + 3|dy|) links first, each dash used as successor/predecessor once.
  3. A chain is a "dotted line" if it has >= min_run dashes and the gaps are
     regular (gap std / mean <= max_gap_cv) -- regularity separates real dotted
     lines from text/neumes that merely line up.
  4. Draw a stroke of the median dash thickness through each accepted chain's
     gaps. Everything else in the mask is copied unchanged.

Usage:
  python dotted_first.py <layer.png|folder> --out-dir DIR [--max-gap 60 ...]
Writes <stem>.png (black ink on white) and <stem>_dotted.json (runs found).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import io
import cv2

from staff_finding import load_mask


def find_gutters(mask, min_w=30, frac=0.1):
    """x-midpoints of wide ink-poor column bands (gutters between text columns, margins)."""
    from scipy.ndimage import uniform_filter1d
    c = uniform_filter1d(mask.sum(0).astype(float), 15)
    if not (c > 0).any():
        return []
    thr = frac * np.median(c[c > 0])
    xs = np.where(c > 0)[0]
    out, st = [], None
    for x in range(xs[0], xs[-1] + 1):
        if c[x] <= thr and st is None:
            st = x
        elif c[x] > thr and st is not None:
            if x - st >= min_w:
                out.append((st + x) / 2)
            st = None
    return out


def find_runs(mask, *, max_gap=None, y_tol=None, slope_tol=0.08, overlap=2,
              min_run=3, max_gap_cv=None, use_gutters=True, max_h_factor=3.0, min_gutter_w=30):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return [], 2.0
    objs = ndi.find_objects(lab)
    comps = []
    for i, sl in enumerate(objs, 1):
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        sub = lab[sl] == i
        rows = np.nonzero(sub.any(1))[0]
        yl = ys.start + float(np.mean(np.nonzero(sub[:, 0])[0])) if sub[:, 0].any() else ys.start + h / 2
        yr = ys.start + float(np.mean(np.nonzero(sub[:, -1])[0])) if sub[:, -1].any() else ys.start + h / 2
        comps.append(dict(x0=xs.start, x1=xs.stop - 1, yl=yl, yr=yr, h=h, w=w, area=int(sub.sum())))
    big = [c for c in comps if c["area"] >= 8] or comps      # statistics from real dashes, not specks
    med_h = float(np.median([c["h"] for c in big]))
    stroke = max(1.0, float(np.median([c["area"] / max(c["w"], 1) for c in big])))
    cand = [c for c in comps if c["area"] >= 3 and c["h"] <= max(max_h_factor * med_h, 3 * stroke)
            and c["w"] >= c["h"]]
    if len(cand) < min_run:
        return [], stroke
    med_w = float(np.median([c["w"] for c in cand if c["area"] >= 8] or [c["w"] for c in cand]))
    max_gap = max_gap or max(4 * med_w, 12 * stroke, 30)
    y_tol = y_tol or max(2.0, 1.5 * stroke)
    cand.sort(key=lambda c: c["x0"])
    xs0 = np.array([c["x0"] for c in cand])

    gutters = find_gutters(mask, min_w=min_gutter_w) if use_gutters else []
    links = []
    for i, a in enumerate(cand):
        hi = np.searchsorted(xs0, a["x1"] + max_gap, side="right")
        for j in range(i + 1, hi):
            b = cand[j]
            gap = b["x0"] - a["x1"]
            if gap < -overlap:
                continue
            if any(a["x1"] < g < b["x0"] for g in gutters):
                continue
            dy = b["yl"] - a["yr"]
            if abs(dy) <= y_tol + slope_tol * max(gap, 0):
                links.append((max(gap, 0) + 3 * abs(dy), i, j))
    links.sort()
    nxt, prv = {}, {}
    for _, i, j in links:
        if i not in nxt and j not in prv:
            nxt[i], prv[j] = j, i
    runs = []
    for i in range(len(cand)):
        if i in prv:
            continue
        chain = [i]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        if len(chain) < min_run:
            continue
        gaps = np.array([max(cand[b]["x0"] - cand[a]["x1"], 0) for a, b in zip(chain, chain[1:])], float)
        cv = float(gaps.std() / gaps.mean()) if gaps.mean() > 0 else 0.0
        if max_gap_cv is not None and gaps.mean() > 0 and cv > max_gap_cv:
            continue
        runs.append(dict(nodes=[cand[k] for k in chain], gap_cv=cv))
    return runs, stroke


def join_runs(mask, runs, stroke):
    out = mask.astype(np.uint8).copy()
    th = max(1, int(round(stroke)))
    for r in runs:
        nd = r["nodes"]
        for a, b in zip(nd, nd[1:]):
            cv2.line(out, (int(a["x1"]), int(round(a["yr"]))), (int(b["x0"]), int(round(b["yl"]))), 1, th)
    return out.astype(bool)


def process(path, out_dir, invert=False, **kw):
    mask = load_mask(str(path), invert=invert)
    runs, stroke = find_runs(mask, **kw)
    joined = join_runs(mask, runs, stroke)
    out_dir.mkdir(parents=True, exist_ok=True)
    io.imsave(str(out_dir / f"{Path(path).stem}.png"), np.where(joined, 0, 255).astype(np.uint8), check_contrast=False)
    info = dict(layer=str(path), stroke=stroke, n_runs=len(runs),
                runs=[dict(n=len(r["nodes"]), x0=r["nodes"][0]["x0"], x1=r["nodes"][-1]["x1"],
                           y=float(np.mean([n["yl"] for n in r["nodes"]])), gap_cv=r["gap_cv"]) for r in runs],
                added_px=int(joined.sum() - mask.sum()))
    json.dump(info, open(out_dir / f"{Path(path).stem}_dotted.json", "w"), indent=1)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--invert", action="store_true")
    p.add_argument("--max-gap", type=float)
    p.add_argument("--min-run", type=int, default=3)
    p.add_argument("--no-gutters", action="store_true", help="allow links across ink-poor column gutters")
    p.add_argument("--min-gutter-w", type=int, default=30, help="min width (px) of ink-poor band to count as a column gutter")
    p.add_argument("--slope-tol", type=float, default=0.08, help="extra y allowance per px of gap")
    p.add_argument("--max-h-factor", type=float, default=3.0, help="blob height limit, x median dash height")
    p.add_argument("--max-gap-cv", type=float, default=None, help="reject runs whose gap std/mean exceeds this (off by default)")
    a = p.parse_args(argv)
    files = []
    for i in a.inputs:
        q = Path(i).expanduser()
        files += sorted(f for f in q.glob("*.png") if not f.name.startswith("._")) if q.is_dir() else [q]
    for f in files:
        info = process(f, Path(a.out_dir).expanduser(), a.invert, max_gap=a.max_gap,
                       min_run=a.min_run, max_gap_cv=a.max_gap_cv, max_h_factor=a.max_h_factor, slope_tol=a.slope_tol, use_gutters=not a.no_gutters, min_gutter_w=a.min_gutter_w)
        print(f"{f.name}: {info['n_runs']} dotted runs, +{info['added_px']} px")


if __name__ == "__main__":
    main()
