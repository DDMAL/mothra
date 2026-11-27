#!/usr/bin/env python3
"""Build the data files for the review viewer (index.html):
   scans/<name>.jpg (original scan, copied unchanged), scans/<name>_preview.jpg (max 1600 px),
   data/pages.json (traces from <name>_lines.json + staff numbering + page notes).
Usage: python3 build_viewer.py INPUT_DIR JSON_DIR VIEWER_DIR"""
import sys, os, json, shutil, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]   # config.py lives in scripts/ (or next to this file)
from config import BASE, PAGES

inp, jsd, out = sys.argv[1:4]
LABELS = {
 'BodleianClarke29_55v': ('Bodleian, MS. Clarke 29', 'fol. 55v'),
 'BodleianClarke29_56r': ('Bodleian, MS. Clarke 29', 'fol. 56r'),
 'CH-Fco_Ms2_108v':      ('CH-Fco, Ms. 2', 'fol. 108v'),
 'D-WIl_Hs2_466r':       ('D-WIl, Hs. 2', 'fol. 466r'),
 'Ms_608_015v':          ('Ms 608', 'fol. 15v'),
 'Ms-608_1v_copy':       ('Ms 608', 'fol. 1v'),
}
NOTES = {
 'BodleianClarke29_55v': [
   'Scan shows the 55v|56r opening. Target: the left page (55v). The right page is not traced.',
   'Five four-line staves in red ink.',
   'Green stretches are mostly where notes, the red Q initial and the red rubric cover the line.',
   'Not traced: the single red ruled line under the last text line (about y 3170). It is not part of a staff.'],
 'BodleianClarke29_56r': [
   'Scan shows the end of 55v at the left edge. Target: the right page (56r).',
   'Three four-line staves in red ink. On the third staff the rubrics are written over the lines; the lines are traced through them.',
   'Not traced: the single red ruled line under "Sanctus" (about y 2172), and the dark text ruling of the rubric block below.'],
 'CH-Fco_Ms2_108v': [
   'Single page (a sliver of the next page shows at the right edge). Twelve four-line staves in red ink.',
   'Lines start after the S initial (staff 1) and the large A initial (staves 9 to 11): no staff lines are drawn under the painted initials.',
   'Staff 7 stops where rubric text takes over its right part. Staff 1 ends at the frame ruling; the cue in the margin beside it is not traced.',
   'The faint second line of staff 5 is traced to the staff end; faint stretches are labelled by the contrast test.'],
 'D-WIl_Hs2_466r': [
   'Single page, two columns (a sliver of the facing page shows at the left). Target: the full page.',
   'The page is ruled in a uniform grid (about 23 px). Each staff uses four grid lines inked in brown, with one red line; several staves also have a short red line drawn inside a space. All inked lines are traced.',
   'Not traced: the faint plummet ruling inside text rows, which carries the text and not the music.',
   'Faint ends of grid lines are extended to the staff ends; where the contrast test cannot see ink they are green.'],
 'Ms_608_015v': [
   'Single page, two columns of eleven four-line red staves.',
   'Show-through of the recto (mirrored notes and text) is ignored.'],
 'Ms-608_1v_copy': [
   'Single page. Music only in the left column: eleven four-line red staves.',
   'The right column is text with text ruling, not traced.'],
}
os.makedirs(os.path.join(out, 'scans'), exist_ok=True); os.makedirs(os.path.join(out, 'data'), exist_ok=True)
pages = []
for name in PAGES:
    c = dict(BASE); c.update(PAGES[name])
    js = json.load(open(os.path.join(jsd, name + '_lines.json')))
    src = os.path.join(inp, name + '.jpg')
    shutil.copyfile(src, os.path.join(out, 'scans', name + '.jpg'))
    im = cv2.imread(src); H, W = im.shape[:2]; s = 1600 / max(H, W)
    cv2.imwrite(os.path.join(out, 'scans', name + '_preview.jpg'),
                cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
    # staff numbering: per column (roi), group by vertical gap, staves numbered top->bottom, left column first
    lines = js['lines']
    meta = {}
    sn = 0
    for ci, roi in enumerate(c['rois']):
        col = [L for L in lines if roi[0] <= np.median([p[0] for p in L['points']]) <= roi[1]]
        col.sort(key=lambda L: np.median([p[1] for p in L['points']]))
        prev = None
        for L in col:
            y = float(np.median([p[1] for p in L['points']]))
            if prev is None or y - prev > c['staff_gap']:
                sn += 1
            prev = y
            meta[L['id']] = (sn, ci + 1)
    rec = []
    for L in lines:
        st, col = meta.get(L['id'], (0, 1))
        rec.append({'id': L['id'], 'staff': st, 'col': col, 'points': L['points'], 'status': L['segment_status']})
    org, fol = LABELS[name]
    pages.append({'name': name, 'org': org, 'folio': fol, 'shape': js['shape'], 'columns': len(c['rois']),
                  'staves': sn, 'notes': NOTES[name], 'lines': rec})
json.dump(pages, open(os.path.join(out, 'data', 'pages.json'), 'w'), separators=(',', ':'))
print('pages', len(pages), 'json bytes', os.path.getsize(os.path.join(out, 'data', 'pages.json')))
