#!/usr/bin/env python3
"""
Staff-line tracer for manuscript scans (written for six DDMAL test scans, 2026-11-26).

Usage:
    python3 staffline_trace.py --input INPUT_DIR --output OUTPUT_DIR [--pages NAME[,NAME...]] [--debug DEBUG_DIR]

Pages and all per-page settings are listed in config.py (keyed by filename without extension).
For each page:
  1. feature image: red-ness (R-G) for red staff lines, darkness (255-G) for brown ink lines;
  2. horizontal-ridge map (negative 2nd derivative of a vertical Gaussian); peaks of the ridge map,
     averaged over vertical strips, give candidate line positions inside the page's region(s) of interest;
  3. strip peaks are linked left-to-right into chains; broken chains are joined;
  4. each chain is tracked column by column; a column counts as visible ink when the line is clearly
     stronger than the bands a few px above AND below it (strict local contrast); the line centre is
     smoothed through visible columns, with running-median rejection of off-line strokes;
  5. optional filters: text-row mask, manual drops, duplicate merging, exclusion boxes (initials/rubrics);
  6. lines are grouped into staves (groups of < min_staff_lines are discarded); within a staff:
     parallelism check against neighbours, ends extended to the staff's common ends where the gap is
     covered by other ink (or is short enough, per config) using a sibling line's shape, long hidden
     stretches re-estimated from a sibling line; added stretches are re-tested for faint ink;
  7. each line is simplified (Douglas-Peucker, <= 0.6 px error, <= 120 px point spacing) into points,
     with one 'visible' / 'inferred' label per segment;
  8. writes <name>_lines.json: {"shape": [H, W], "lines": [{"id", "points", "segment_status"}]}.

Requires: python3, numpy, scipy, opencv-python (cv2).
"""
import argparse, json, os, sys
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.signal import find_peaks, medfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BASE, PAGES


# ----------------------------------------------------------------------------- features
def feature(im, mode):
    b, g, r = [im[:, :, i].astype(np.float32) for i in range(3)]
    if mode == 'red':
        return r - g
    if mode == 'dark':
        return 255.0 - g
    raise ValueError(mode)


def ridge(F, sig):
    return -ndi.gaussian_filter(F, (sig, 0), order=(2, 0))


# ----------------------------------------------------------------------------- detection
def strip_peaks(R, roi, W, thr, mind):
    x0, x1, y0, y1 = roi
    out = []
    for xs in range(x0, x1 - W // 2, W // 2):
        xe = min(xs + W, x1)
        p = R[y0:y1, xs:xe].mean(axis=1)
        pk, _ = find_peaks(p, height=thr, distance=mind)
        out.append(((xs + xe) / 2.0, [(y0 + k, float(p[k])) for k in pk]))
    return out


def link(strips, tol, maxgap):
    chains, active = [], []
    for xc, pks in strips:
        cand = []
        for ai, (ci, lx, ly, sl, g) in enumerate(active):
            yp = ly + sl * (xc - lx)
            for pi, (y, s) in enumerate(pks):
                d = abs(y - yp)
                if d < tol:
                    cand.append((d, ai, pi))
        cand.sort()
        am, used = set(), set()
        for d, ai, pi in cand:
            if ai in am or pi in used:
                continue
            am.add(ai); used.add(pi)
            ci, lx, ly, sl, g = active[ai]
            y, s = pks[pi]
            ch = chains[ci]
            ch.append((xc, y, s))
            if len(ch) >= 2:
                xs = np.array([c[0] for c in ch[-5:]]); ys = np.array([c[1] for c in ch[-5:]])
                sl = float(np.clip(np.polyfit(xs, ys, 1)[0], -0.05, 0.05))
            active[ai] = (ci, xc, y, sl, 0)
        new = []
        for ai, a in enumerate(active):
            if ai in am:
                new.append(a)
            else:
                ci, lx, ly, sl, g = a
                if g + 1 <= maxgap:
                    new.append((ci, lx, ly, sl, g + 1))
        for pi, (y, s) in enumerate(pks):
            if pi not in used:
                chains.append([(xc, y, s)])
                new.append((len(chains) - 1, xc, y, 0.0, 0))
        active = new
    return chains


def chain_xy(ch):
    xs = np.array([c[0] for c in ch], float); ys = np.array([c[1] for c in ch], float)
    o = np.argsort(xs)
    return xs[o], ys[o]


def join_chains(chains, tol, maxjoin):
    """join chains A,B when B starts after A ends and B continues A's trajectory"""
    chains = [list(c) for c in chains]
    changed = True
    while changed:
        changed = False
        best = None
        for i, A in enumerate(chains):
            ax, ay = chain_xy(A)
            sa = np.polyfit(ax[-4:], ay[-4:], 1)[0] if len(ax) >= 2 else 0
            for j, B in enumerate(chains):
                if i == j:
                    continue
                bx, by = chain_xy(B)
                gap = bx[0] - ax[-1]
                if gap <= 0 or gap > maxjoin:
                    continue
                sb = np.polyfit(bx[:4], by[:4], 1)[0] if len(bx) >= 2 else 0
                ym = 0.5 * (ay[-1] + sa * gap) + 0.5 * by[0]
                d = abs(ay[-1] + 0.5 * (sa + sb) * gap - by[0])
                if d < tol and (best is None or d < best[0]):
                    best = (d, i, j)
        if best:
            d, i, j = best
            chains[i] = chains[i] + chains[j]
            del chains[j]
            changed = True
    return chains


# ----------------------------------------------------------------------------- tracking
def subpix(col, k):
    if 0 < k < len(col) - 1:
        a, b, c = col[k - 1], col[k], col[k + 1]
        den = a - 2 * b + c
        if den < 0:
            return k + 0.5 * (a - c) / den
    return float(k)


def sample_max(M, xs, yc, t):
    H = M.shape[0]
    ys = np.zeros(len(xs)); v = np.zeros(len(xs))
    for i, x in enumerate(xs):
        lo = max(int(round(yc[i] - t)), 0); hi = min(int(round(yc[i] + t)) + 1, H)
        col = M[lo:hi, x]; k = int(np.argmax(col))
        ys[i] = lo + subpix(col, k); v[i] = col[k]
    return ys, v


def contrast(Fs, xs, ys, d, t, strict=False):
    """line strength minus the bands d px above and below (robust to +-t px y error).
    strict=True uses the stronger of the two bands (both sides must be clean)."""
    H = Fs.shape[0]
    yb, v = sample_max(Fs, xs, ys, t)
    yi = np.clip(np.round(yb).astype(int), 0, H - 1)
    up = Fs[np.clip(yi - d, 0, H - 1), xs]; dn = Fs[np.clip(yi + d, 0, H - 1), xs]
    return v - (np.maximum(up, dn) if strict else 0.5 * (up + dn))


def runs(mask):
    out, n, i = [], len(mask), 0
    while i < n:
        j = i
        while j < n and mask[j] == mask[i]:
            j += 1
        out.append((i, j, bool(mask[i]))); i = j
    return out


def clean_mask(m, minrun):
    """merge runs shorter than minrun into their neighbours (gaps first, then blips; also at the ends)"""
    m = m.copy()
    for val in (False, True):
        rs = runs(m)
        for k, (a, b, v) in enumerate(rs):
            if v == val and (b - a) < minrun and len(rs) > 1:
                m[a:b] = not val
    return m


def robust_good(xs, ys, good, win, maxdev):
    """drop 'good' columns whose y departs from a running median (over good columns, x-window win)"""
    g = good.copy()
    for _ in range(2):
        gi = np.where(g)[0]
        if len(gi) < 5:
            return g
        gx = xs[gi]; gy = ys[gi]
        lo = np.searchsorted(gx, gx - win / 2); hi = np.searchsorted(gx, gx + win / 2)
        med = np.array([np.median(gy[a:b]) for a, b in zip(lo, hi)])
        bad = np.abs(gy - med) > maxdev
        if not bad.any():
            break
        g[gi[bad]] = False
    return g


def smooth_fill(xs, ys, good, sm):
    out = ys.copy()
    if good.sum() < 3:
        return out
    gx = xs[good]; gy = ys[good]
    k = min(len(gy) // 2 * 2 - 1, 2 * (sm // 2) + 1)
    gm = medfilt(gy, k) if k >= 3 else gy
    keep = np.abs(gy - gm) < 2.5
    if keep.sum() >= 2:
        gx = gx[keep]; gy = gy[keep]
    yi = np.interp(xs, gx, gy)
    return ndi.gaussian_filter1d(yi, max(sm / 3.0, 1.0), mode='nearest')


def track_line(Rt, Fs, ch, c, roi):
    t = c['tol_fine']; ext = c['extend']; X0, X1 = roi[0], roi[1]
    cx, cy = chain_xy(ch)
    if len(cx) >= 2:
        n = min(3, len(cx) - 1)
        sl0 = (cy[n] - cy[0]) / (cx[n] - cx[0]); sl1 = (cy[-1] - cy[-1 - n]) / (cx[-1] - cx[-1 - n])
    else:
        sl0 = sl1 = 0.0
    xa = int(max(X0, cx[0] - ext)); xb = int(min(X1 - 1, cx[-1] + ext))
    xs = np.arange(xa, xb + 1)
    yp = np.interp(xs, cx, cy)
    yp = np.where(xs < cx[0], cy[0] + sl0 * (xs - cx[0]), yp)
    yp = np.where(xs > cx[-1], cy[-1] + sl1 * (xs - cx[-1]), yp)
    inside = (xs >= cx[0]) & (xs <= cx[-1])
    d = c['bgd']; et = c['ev_tol']
    y = yp
    for tol in (t, max(2.0, t / 2.5)):
        y1, v1 = sample_max(Rt, xs, y, tol)
        C1 = contrast(Fs, xs, y1, d, 1.5, strict=True)
        ref = np.percentile(C1[inside] if inside.any() else C1, 80)
        good = (C1 > c['good_rel'] * ref) & (v1 > 0)
        good = robust_good(xs, y1, good, c['robwin'], c['maxdev'])
        y = smooth_fill(xs, y1, good, c['smooth'])
    C = contrast(Fs, xs, y, d, et, strict=c['ev_strict'])
    ref = np.percentile(C[inside] if inside.any() else C, 80)
    if c['local_ref']:
        # running 80th percentile so that a line changing colour (red <-> brown) is judged locally
        step = 10; half = c['local_ref'] // 2
        idx = np.arange(0, len(C), step)
        loc = np.array([np.percentile(C[max(0, i - half):i + half + 1], 80) for i in idx])
        refx = np.interp(np.arange(len(C)), idx, loc)
        refx = np.maximum(refx, c['local_floor'] * ref)
    else:
        refx = ref
    ev = (C > c['ev_rel'] * refx) & (C > c['ev_abs'])
    ev = clean_mask(ev, c['minrun'])
    w = c['endwin']
    cv = np.convolve(ev.astype(float), np.ones(w) / w, mode='same')
    ok = np.where(cv >= 0.6)[0]
    if len(ok) == 0:
        return None
    evi = np.where(ev)[0]
    a = evi[evi >= ok[0] - w // 2][0]; b = evi[evi <= ok[-1] + w // 2][-1]
    return dict(xs=xs[a:b + 1].copy(), ys=y[a:b + 1].copy(), ev=ev[a:b + 1].copy(), ref=float(ref))


# ----------------------------------------------------------------------------- staff-level logic
def yat(L, x):
    return float(np.interp(x, L['xs'], L['ys']))


def group_staves(lines, gap):
    lines.sort(key=lambda L: np.median(L['ys']))
    staves, cur = [], []
    for L in lines:
        if cur and np.median(L['ys']) - np.median(cur[-1]['ys']) > gap:
            staves.append(cur); cur = []
        cur.append(L)
    if cur:
        staves.append(cur)
    return staves


def sibling_y(L, sibs, xs, side_x):
    """y along xs predicted from the nearest sibling that covers xs, keeping L's offset at side_x"""
    best = None
    for S in sibs:
        if S is L or S['xs'][0] > xs.min() or S['xs'][-1] < xs.max():
            continue
        dy = abs(np.median(S['ys']) - np.median(L['ys']))
        if best is None or dy < best[0]:
            best = (dy, S)
    if best is None:
        return None
    S = best[1]
    off = yat(L, side_x) - yat(S, side_x)
    return np.interp(xs, S['xs'], S['ys']) + off


def text_bands(im, roi, tm):
    """rows of dense, thick dark strokes (text lines) inside roi -> list of (y0, y1)"""
    x0, x1, y0, y1 = roi
    g = im[:, :, 1].astype(np.float32)
    small = g[::4, ::4]
    bg = cv2.resize(ndi.median_filter(small, size=25), (g.shape[1], g.shape[0]))
    ink = ((bg - g) > tm['thr']).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((tm['open'], 1), np.uint8))   # drop thin horizontal lines
    p = ndi.uniform_filter1d(ink[:, x0 + 30:x1 - 30].mean(axis=1), 9)
    on = p > tm['frac']
    bands = [(a, b) for a, b, v in runs(on[y0:y1]) if v and b - a >= tm['minh']]
    bands = [(y0 + a, y0 + b) for a, b in bands]
    # extra bands listed in config as (y0, y1, x): applied only to the column (roi) containing x
    return bands + [(b[0], b[1]) for b in tm.get('extra', []) if len(b) < 3 or x0 <= b[2] <= x1]


def ink_mask(im, thr_dark, thr_sat):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    g = im[:, :, 1].astype(np.int16)
    return (g < thr_dark) | (hsv[:, :, 1] > thr_sat)


def extend_ends(staff, ink, Fs, c):
    """extend a line's end to the staff's common end when the missing stretch is covered by other ink
    (or, if c['short_ext'] allows, when it is short).  Partial lines (much shorter than the staff's
    other lines, e.g. extra red F-line segments) are never extended.  The added stretch is re-checked
    for faint ink with the same contrast test as the tracker."""
    if len(staff) < 2:
        return
    band = c['occl_band']
    lens = np.array([L['xs'][-1] - L['xs'][0] for L in staff])
    full = [L for L, n in zip(staff, lens) if n >= c['partial_frac'] * np.median(lens)]
    if c.get('grid_sp'):
        # an extra line drawn inside a space of the ruled grid (both neighbours closer than a grid step)
        # is not a grid line: never extend it
        med = {id(L): np.median(L['ys']) for L in staff}
        def in_space(L):
            d = [med[id(S)] - med[id(L)] for S in staff if S is not L]
            up = [-x for x in d if x < 0]; dn = [x for x in d if x > 0]
            return bool(up) and bool(dn) and min(up) < 0.7 * c['grid_sp'] and min(dn) < 0.7 * c['grid_sp']
        ext_ok = [L for L in full if not in_space(L)]
    else:
        ext_ok = full
    if len(full) < 2:
        return
    for side in ('L', 'R'):
        ends = np.array([L['xs'][0] if side == 'L' else L['xs'][-1] for L in full])
        target = int(np.median(ends) if len(full) < 4 else np.sort(ends)[1 if side == 'L' else -2])
        for L in ext_ok:
            e = L['xs'][0] if side == 'L' else L['xs'][-1]
            gaplen = (e - target) if side == 'L' else (target - e)
            if gaplen <= c['minrun']:
                continue
            xs = np.arange(target, e) if side == 'L' else np.arange(e + 1, target + 1)
            yp = sibling_y(L, staff, xs, e)
            if yp is None:
                continue
            yi = np.clip(np.round(yp).astype(int), band, ink.shape[0] - band - 1)
            cov = np.mean([ink[yi[k] - band:yi[k] + band + 1, xs[k]].any() for k in range(len(xs))])
            if cov >= c['occl_cov'] or gaplen <= c['short_ext']:
                C = contrast(Fs, xs, yp, c['bgd'], c['ev_tol'], strict=c['ev_strict'])
                ref = min(L['ref'], min(S['ref'] for S in full))   # faintest full line of the staff
                evx = (C > c['ev_rel'] * ref) & (C > c['ev_abs'])
                if side == 'L':
                    L['xs'] = np.concatenate([xs, L['xs']]); L['ys'] = np.concatenate([yp, L['ys']])
                    L['ev'] = clean_mask(np.concatenate([evx, L['ev']]), c['minrun'])
                else:
                    L['xs'] = np.concatenate([L['xs'], xs]); L['ys'] = np.concatenate([L['ys'], yp])
                    L['ev'] = clean_mask(np.concatenate([L['ev'], evx]), c['minrun'])


def refill_gaps(staff, c):
    """re-estimate y in long hidden stretches from the nearest sibling with ink there"""
    for L in staff:
        for a, b, v in runs(L['ev']):
            if v or (b - a) < c['sib_gap'] or (a == 0 and b == len(L['xs'])):
                continue
            xs = L['xs'][a:b]
            best = None
            for S in staff:
                if S is L or S['xs'][0] > xs[0] - 5 or S['xs'][-1] < xs[-1] + 5:
                    continue
                i0 = np.searchsorted(S['xs'], xs[0]); vis = S['ev'][i0:i0 + len(xs)].mean()
                dy = abs(np.median(S['ys']) - np.median(L['ys']))
                score = dy / (0.2 + vis)
                if best is None or score < best[0]:
                    best = (score, S)
            if best is None:
                continue
            S = best[1]
            ys_s = np.interp(xs, S['xs'], S['ys'])
            offl = L['ys'][a - 1] - np.interp(xs[0] - 1, S['xs'], S['ys']) if a > 0 else None
            offr = L['ys'][b] - np.interp(xs[-1] + 1, S['xs'], S['ys']) if b < len(L['xs']) else None
            offl = offr if offl is None else offl
            offr = offl if offr is None else offr
            off = np.linspace(offl, offr, len(xs))
            L['ys'][a:b] = ys_s + off


def fix_parallel(staff, c):
    """a full line that departs from BOTH neighbours (which agree with each other) is re-placed between
    them and marked inferred there (catches a tracker drifting onto neumes/letters)"""
    tol = c['par_tol']
    if not tol:
        return
    lens = np.array([L['xs'][-1] - L['xs'][0] for L in staff])
    full = sorted([L for L, n in zip(staff, lens) if n >= c['partial_frac'] * np.median(lens)],
                  key=lambda L: np.median(L['ys']))
    win = c['par_win']
    for i in range(1, len(full) - 1):
        A, L, B = full[i - 1], full[i], full[i + 1]
        xs = L['xs']
        m = (xs >= max(A['xs'][0], B['xs'][0])) & (xs <= min(A['xs'][-1], B['xs'][-1]))
        if m.sum() < 50:
            continue
        x = xs[m]; y = L['ys'][m]
        ya = np.interp(x, A['xs'], A['ys']); yb = np.interp(x, B['xs'], B['ys'])
        dA = y - ya; dB = yb - y
        k = max(3, (win // 2) * 2 + 1)
        mA = ndi.median_filter(dA, size=min(k, len(dA) // 2 * 2 - 1 if len(dA) > 2 else 1), mode='nearest')
        mB = ndi.median_filter(dB, size=min(k, len(dB) // 2 * 2 - 1 if len(dB) > 2 else 1), mode='nearest')
        devA = dA - mA; devB = dB - mB
        bad = (np.abs(devA) > tol) & (np.abs(devB) > tol) & (np.sign(devA) == -np.sign(devB))
        if not bad.any():
            continue
        bad = ndi.binary_dilation(bad, iterations=c['minrun'])
        pred = 0.5 * ((ya + mA) + (yb - mB))
        idx = np.where(m)[0][bad]
        L['ys'][idx] = pred[bad]
        L['ev'][idx] = False
        L['ys'] = ndi.gaussian_filter1d(L['ys'], 3, mode='nearest')


def merge_dups(lines, c):
    """merge lines that run on the same ink: if a weaker line coincides (|dy| < c['dup']) with a stronger
    one over >= 30 % of their overlap, it is absorbed; only its coinciding stretches (and a continuation
    beyond the stronger line's end, if it meets it) are kept, so a branch that drifted off is discarded"""
    lines = sorted(lines, key=lambda L: -L['ev'].sum())
    keep = []
    for L in lines:
        target = None
        for K in keep:
            lo = max(L['xs'][0], K['xs'][0]); hi = min(L['xs'][-1], K['xs'][-1])
            if hi - lo < 10:
                continue
            xx = np.arange(lo, hi)
            dy = np.abs(np.interp(xx, L['xs'], L['ys']) - np.interp(xx, K['xs'], K['ys']))
            if np.mean(dy < c['dup']) > 0.3:
                target = K; break
        if target is None:
            keep.append(L); continue
        K = target
        x0 = min(K['xs'][0], L['xs'][0]); x1 = max(K['xs'][-1], L['xs'][-1])
        xs = np.arange(x0, x1 + 1)
        inK = (xs >= K['xs'][0]) & (xs <= K['xs'][-1]); inL = (xs >= L['xs'][0]) & (xs <= L['xs'][-1])
        evK = np.zeros(len(xs), bool); evL = np.zeros(len(xs), bool)
        evK[inK] = K['ev']; evL[inL] = L['ev']
        yK = np.interp(xs, K['xs'], K['ys']); yL = np.interp(xs, L['xs'], L['ys'])
        close = inL & (np.abs(yL - yK) < c['dup'])
        # continuation of L beyond K's ends, only if L meets K at that end
        ext = np.zeros(len(xs), bool)
        if L['xs'][0] < K['xs'][0] and abs(np.interp(K['xs'][0], L['xs'], L['ys']) - K['ys'][0]) < c['dup']:
            ext |= xs < K['xs'][0]
        if L['xs'][-1] > K['xs'][-1] and abs(np.interp(K['xs'][-1], L['xs'], L['ys']) - K['ys'][-1]) < c['dup']:
            ext |= xs > K['xs'][-1]
        sel = inK | ext
        ys = np.where(inK, yK, yL)
        ev = evK | (evL & (close | ext))
        K['xs'], K['ys'], K['ev'] = xs[sel], ys[sel], clean_mask(ev[sel], c['minrun'])
    return keep


# ----------------------------------------------------------------------------- output
def dp_simplify(pts, eps):
    if len(pts) < 3:
        return [0, len(pts) - 1]
    a, b = pts[0], pts[-1]
    ab = b - a; n = np.hypot(*ab)
    d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / max(n, 1e-9)
    k = int(np.argmax(d))
    if d[k] > eps:
        left = dp_simplify(pts[:k + 1], eps); right = dp_simplify(pts[k:], eps)
        return left[:-1] + [i + k for i in right]
    return [0, len(pts) - 1]


def to_points(L, eps, maxstep):
    xs, ys, ev = L['xs'], L['ys'], L['ev']
    pts, labs = [], []
    for a, b, v in runs(ev):
        e = min(b, len(xs) - 1)              # run covers columns a..b (shares boundary with next run)
        seg = np.stack([xs[a:e + 1], ys[a:e + 1]], 1).astype(float)
        idx = dp_simplify(seg, eps)
        # enforce max spacing between points
        full = [idx[0]]
        for i in idx[1:]:
            p = full[-1]
            while i - p > maxstep:
                p += maxstep; full.append(p)
            full.append(i)
        sel = seg[sorted(set(full))]
        if pts:
            sel = sel[1:]
        for k, p in enumerate(sel):
            pts.append([int(p[0]), round(float(p[1]), 1)])
            labs.append('visible' if v else 'inferred')
    # drop any point that does not advance in x (guards against 1-column runs)
    dedup = [pts[0]] if pts else []
    for p in pts[1:]:
        if p[0] > dedup[-1][0]:
            dedup.append(p)
    pts = dedup
    # labs[k] currently refers to the run of the k-th *emitted* point; segment k (pts k->k+1)
    # belongs to the run that contains pts[k+1]; rebuild precisely:
    labs = []
    for k in range(len(pts) - 1):
        xm = 0.5 * (pts[k][0] + pts[k + 1][0])
        i = int(np.clip(np.searchsorted(xs, xm), 0, len(xs) - 1))
        labs.append('visible' if ev[i] else 'inferred')
    return pts, labs


# ----------------------------------------------------------------------------- page driver
def process(name, im, debug=None):
    c = dict(BASE); c.update(PAGES[name])
    H, W = im.shape[:2]
    F = feature(im, c['mode'])
    R0 = ridge(F, c['sig'])
    Rt = ndi.uniform_filter1d(R0, c['lx_t'], axis=1)
    Fs = ndi.uniform_filter1d(ndi.gaussian_filter1d(F, 1.0, axis=0), 3, axis=1)
    ink = ink_mask(im, c['ink_dark'], c['ink_sat'])
    out_lines = []
    for roi in c['rois']:
        st = strip_peaks(R0, roi, c['W'], c['thr'], c['mind'])
        ch = link(st, c['tol'], c['maxgap'])
        ch = [q for q in ch if len(q) >= 2]
        ch = join_chains(ch, c['tol'], c['maxjoin'])
        ch = [q for q in ch if len(q) >= c['minchain']]
        lines = []
        for q in ch:
            L = track_line(Rt, Fs, q, c, roi)
            if L is None:
                continue
            keep_anyway = any(abs(np.median(L['ys']) - ky) < 4 and L['xs'][0] <= kx <= L['xs'][-1]
                              for ky, kx in c.get('keep', []))
            if not keep_anyway and (L['xs'][-1] - L['xs'][0] < c['minlen'] or L['ev'].mean() < c['minvis']):
                continue
            lines.append(L)
        # merge duplicates (two chains on the same ink)
        lines = merge_dups(lines, c)
        # optional: drop lines lying in text rows (text-baseline ruling, letter edges)
        if c.get('textmask'):
            tm = c['textmask']
            bands = text_bands(im, roi, tm)
            lines = [L for L in lines if not any(a - tm['pad_top'] <= np.median(L['ys']) <= b + tm['pad_bot'] for a, b in bands)]
        # manual drops by (roi-local) median y
        for (yd, tol) in c.get('drop', []):
            lines = [L for L in lines if not (abs(np.median(L['ys']) - yd) < tol and roi[0] <= np.median(L['xs']) <= roi[1])]
        # manual per-line edits recorded in config (clip extents / force a stretch to 'inferred')
        for ed in c.get('edits', []):
            for L in lines:
                if abs(np.median(L['ys']) - ed['y']) < ed.get('tol', 6) and L['xs'][0] <= ed['x'] <= L['xs'][-1]:
                    apply_edit(L, ed)
        lines = [L for L in lines if len(L['xs']) > 1]
        lines = apply_boxes(lines, c.get('boxes', []))
        staves = group_staves(lines, c['staff_gap'])
        # a lone ruled line that is not part of any staff is not a staff line
        staves = [st_ for st_ in staves if len(st_) >= c['min_staff_lines']]
        for st_ in staves:
            fix_parallel(st_, c)
        lines = merge_dups([L for st_ in staves for L in st_], c)
        staves = group_staves(lines, c['staff_gap'])
        for st_ in staves:
            extend_ends(st_, ink, Fs, c)
            refill_gaps(st_, c)
        lines = [L for st_ in staves for L in st_]
        lines = apply_boxes(lines, c.get('boxes', []))
        out_lines += lines
    out_lines = [L for L in out_lines if len(L['xs']) > 1]
    out_lines.sort(key=lambda L: (column_of(L, c), np.median(L['ys'])))
    js = {'shape': [int(H), int(W)], 'lines': []}
    for i, L in enumerate(out_lines):
        pts, labs = to_points(L, c['dp_eps'], c['maxstep'])
        js['lines'].append({'id': i, 'points': pts, 'segment_status': labs})
    return js, out_lines


def column_of(L, c):
    xm = np.median(L['xs'])
    for k, r in enumerate(c['rois']):
        if r[0] <= xm <= r[1]:
            return k
    return 99


def apply_boxes(lines, boxes):
    """remove trace columns falling inside exclusion boxes (x0, y0, x1, y1), e.g. painted initials or
    rubric text that occupy the staff area; keep the longest remaining run of each line"""
    out = []
    for L in lines:
        keep = np.ones(len(L['xs']), bool)
        for x0, y0, x1, y1 in boxes:
            keep &= ~((L['xs'] >= x0) & (L['xs'] <= x1) & (L['ys'] >= y0) & (L['ys'] <= y1))
        if keep.all():
            out.append(L); continue
        rs = [(a, b) for a, b, v in runs(keep) if v]
        if not rs:
            continue
        a, b = max(rs, key=lambda r: r[1] - r[0])
        if b - a < 50:
            continue
        for k in ('xs', 'ys', 'ev'):
            L[k] = L[k][a:b]
        out.append(L)
    return out


def apply_edit(L, ed):
    xs = L['xs']
    if 'xmin' in ed or 'xmax' in ed:
        m = (xs >= ed.get('xmin', -1)) & (xs <= ed.get('xmax', 10 ** 9))
        for k in ('xs', 'ys', 'ev'):
            L[k] = L[k][m]
    if 'infer' in ed:                       # force a range to 'inferred'
        a, b = ed['infer']
        L['ev'][(L['xs'] >= a) & (L['xs'] <= b)] = False
    if 'visible' in ed:
        a, b = ed['visible']
        L['ev'][(L['xs'] >= a) & (L['xs'] <= b)] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--pages', default='')
    ap.add_argument('--debug', default='')
    a = ap.parse_args()
    names = a.pages.split(',') if a.pages else list(PAGES)
    os.makedirs(a.output, exist_ok=True)
    for n in names:
        im = cv2.imread(os.path.join(a.input, n + '.jpg'))
        js, lines = process(n, im)
        with open(os.path.join(a.output, n + '_lines.json'), 'w') as f:
            json.dump(js, f, separators=(',', ':'))
        nv = sum(s == 'visible' for L in js['lines'] for s in L['segment_status'])
        print(f"{n}: {len(js['lines'])} lines, {nv} visible / "
              f"{sum(len(L['segment_status']) for L in js['lines'])} segments")
        if a.debug:
            import pickle
            os.makedirs(a.debug, exist_ok=True)
            pickle.dump(lines, open(os.path.join(a.debug, n + '.pkl'), 'wb'))


if __name__ == '__main__':
    main()
