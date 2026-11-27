#!/usr/bin/env python3
"""Render QA tiles from a *_lines.json: original crop on top, overlay below.
Usage: python3 render_check.py IMAGE JSON x0 y0 x1 y1 scale OUT.jpg [thickness] [--ids]"""
import sys, json, cv2, numpy as np
img, jsf, x0, y0, x1, y1, sc, out = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7]), float(sys.argv[7]), sys.argv[8]
th = int(sys.argv[9]) if len(sys.argv) > 9 and sys.argv[9].isdigit() else 2
ids = '--ids' in sys.argv
im = cv2.imread(img); js = json.load(open(jsf))
vis = im.copy()
for L in js['lines']:
    P = np.array(L['points'], float)
    for k, s in enumerate(L['segment_status']):
        col = (255, 80, 0) if s == 'visible' else (0, 190, 0)
        cv2.line(vis, tuple(np.round(P[k]).astype(int)), tuple(np.round(P[k+1]).astype(int)), col, th, cv2.LINE_AA)
    if ids:
        for P0 in (P[0], P[-1]):
            cv2.putText(vis, str(L['id']), (int(P0[0]) + 4, int(P0[1]) - 4), 0, 0.9, (0, 0, 255), 2)
a = cv2.resize(im[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
b = cv2.resize(vis[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
cv2.imwrite(out, np.vstack([a, np.full((6, a.shape[1], 3), 255, np.uint8), b]))
