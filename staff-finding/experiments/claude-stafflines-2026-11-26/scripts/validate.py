#!/usr/bin/env python3
"""Validate *_lines.json files against the requested schema.  Usage: python3 validate.py OUTPUT_DIR IMAGE_DIR"""
import sys, json, glob, os, cv2
ok = True
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*_lines.json'))):
    js = json.load(open(f)); name = os.path.basename(f)[:-len('_lines.json')]
    im = cv2.imread(os.path.join(sys.argv[2], name + '.jpg')); H, W = im.shape[:2]
    errs = []
    if js['shape'] != [H, W]: errs.append('shape mismatch')
    ids = [L['id'] for L in js['lines']]
    if len(set(ids)) != len(ids) or not all(isinstance(i, int) for i in ids): errs.append('ids')
    nseg = nvis = 0
    for L in js['lines']:
        P = L['points']; S = L['segment_status']
        if len(P) < 2 or len(S) != len(P) - 1: errs.append(f"line {L['id']}: label count")
        if any(P[k + 1][0] <= P[k][0] for k in range(len(P) - 1)): errs.append(f"line {L['id']}: x not increasing")
        if any(not (0 <= x < W and 0 <= y < H) for x, y in P): errs.append(f"line {L['id']}: out of bounds")
        if any(s not in ('visible', 'inferred') for s in S): errs.append(f"line {L['id']}: bad label")
        nseg += len(S); nvis += S.count('visible')
    ok &= not errs
    print(f"{name}: shape={js['shape']} lines={len(js['lines'])} segments={nseg} visible={nvis} {'OK' if not errs else errs[:5]}")
sys.exit(0 if ok else 1)
