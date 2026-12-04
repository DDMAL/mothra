# Process notes: neume and sign boxes for test0, test1, test2

## Files read
- `test0.png` (795 × 1145), `test1.jpg` (795 × 1145), `test2.png` (1064 × 1342). These were the three uploaded scans, copied unchanged into `scans/`.
- No other material was used. There was no web search, no reference images and no pretrained model. The notation, neume names and sign names come from looking at the scans, plus general knowledge of chant notation.

## Target pages
- **test0**: the right-hand page. A narrow strip of the facing page shows at the left edge and was skipped.
- **test1**: the left-hand page. A narrow strip of the facing page shows at the right edge and was skipped.
- **test2**: a single page. The right side is the book's fore-edge, not a second page.

The target page was clear in every case, so I didn't need to ask.

## Notation
All three pages use **Gothic (Hufnagel) notation**. That is the value in each JSON's `notation` field. What led to that:
- The staves have four lines, with F and C clefs, often both clefs together at the start of a staff.
- Single notes are drawn as "horseshoe-nail" shapes: a small head on a stem (the virga). There are also small rhomb or diamond puncta. Notes are not square Roman heads.
- Two-note and three-note neumes are built from those strokes joined by hairlines.
- Custodes appear at line ends, and the text is Gothic textura.

## What is in the JSON
`predictions` holds everything on the target page that is neither a staff line nor text:
- **Neumes** come first, with ids 1…N. These ids and boxes are unchanged from the first delivery.
- **Other musical signs** follow, with ids N+1 onward. Their labels are `"C clef"`, `"F clef"`, `"custos"`, `"flat"`, `"bar line"`, or `null` when a sign is present but its kind is unclear.

Within each group, ids run staff by staff, from left to right.

## Steps (code in `scripts/`, run from the project folder)
1. **Staff lines** (`find_lines.py`). For each row I measured how much darker it is than the rows 4 px above and below it. Thin staff lines stand out on this measure, and thick letters cancel out. Peaks were collected in narrow vertical strips. A small slope search then fitted straight lines, which handles the skew in test2.
   - Some text edges were also picked up as lines, so I chose the real staff lines by eye on overlays. `line_scores.py` gave a helper score for this. The chosen line heights are in `staff_config.json`: 6 staves on test0, 6 on test1, 8 on test2.
2. **Ink and candidates** (`extract.py`).
   - The ink mask marks pixels darker than the local background (41 px median), using hysteresis so faint hairlines attached to strokes are kept.
   - Red and orange rubrics were excluded.
   - Staff lines were erased wherever no note stroke crosses them.
   - Connected components lying inside each staff band became candidates. Components that touch or overlap horizontally were pre-merged.
3. **Neumes: manual grouping and naming** (`ANN` in `annotations.py`). I reviewed every staff on 3–8× zoomed crops (made with `review.py` and `zoom.py`), using a contrast-flattened view for the stained test2. For each neume I picked the candidate(s) or component(s) that make it up, split where needed by an x/y range or by component id, and named it.
4. **Other signs** (`SIGNS` in `annotations.py`). This was added after a follow-up request for all non-staff-line, non-text information.
   - `unused.py` lists every ink component in the staff bands that is not part of a neume box. `contact_sheet.py` tiles each of them with its surrounding staff so I could sort them by eye.
   - Each one was sorted as clef, custos, flat, bar line, text fragment, or stain/speck/page edge. Only the musical signs were kept.
   - Unclear spots got extra zooms.
   - Faint signs were grown at a lower ink threshold, limited to a small window: custos hairline tails, faint bar lines, and the F clef on test2's water-stained staff 7. Where a tail is separated from its head by a 2–3 px gap, a small bridge setting joins them for that window only (`grow`, `win`, `close` in `build_outputs.py`).
   - `sign_sheet.py` renders every final sign box for checking.
5. **Export** (`build_outputs.py`). Each box is the tight bounding box of the selected ink pixels, in original scan pixels with the origin at the top left. Nothing was resized or cropped. A check confirmed that ids run 1…N, every box lies inside the image, and the keys match the requested structure.
6. **Viewer** (`build_viewer.py` builds it from the template in `viewer/`). It reads the exported JSON files directly, so the page shows exactly the same boxes and labels: neumes with solid outlines, other signs with dashed outlines. I checked it in headless Chrome with Playwright (`check_viewer.py`).

## Judgment calls
- **Not boxed**:
  - staff lines and all text, including rubrics, initials, letter strokes poking into the staff band, and text punctuation (for example, a diamond-shaped punctus inside test0's text line);
  - stains, specks, page edges, the gutter, and the margin ruling (a vertical frame line, such as the one at the end of test2's staff 3, is ruling, not a bar line);
  - the facing-page strips.
- **Neume names**:
  - virga = a single stemmed note; punctum = a single rhomb or head with no stem.
  - pes = a low head joined to a higher stemmed note on its right.
  - clivis = a high note falling to a lower one.
  - torculus = low–high–low.
  - porrectus = high–low–high.
  - scandicus = three rising notes; climacus = a virga followed by falling rhombs.
  - One test0 group on staff 4 (three rising rhombs plus a clivis on one syllable) is labelled **scandicus flexus**.
- **Sign names**:
  - C clef = a "c" shape.
  - F clef = a small head with a diagonal tail down to the left, or the "f"-shaped form at the top of test0 and test1. Its line sits a fifth below the C clef, which confirmed the reading.
  - custos = a small head with a thin rising hairline at a staff's end.
  - flat = a "b" shape.
  - bar line = a thin vertical stroke across the staff.
- **Grouping**:
  - Separate strokes count as one neume only when they are joined by a hairline or sit tight together as one figure. A virga followed by loose rhombs a little apart is boxed as separate neumes, except in the one climacus.
  - Where a clef touches a note or the other clef, I split them by pixel range: test0 staff 2 (F clef and virga), test2 staff 5 (C clef and F clef, joined by the margin ruling).
  - A custos box includes its hairline tail as far as the ink can be detected.
- **Uncertain (`label: null`, 8 boxes, all on test2)**:
  - Neumes 35, 75, 77, 120, 145, 148 and 150 are smudged, faint or water-stained, so their shape can't be read reliably.
  - Sign 152 is a very faint mark in the left margin of staff 1, where a clef should be. It may be a faded clef, but I couldn't tell.
  - Several other boxes on test2's last staff are also low-confidence because the ink is very faint there.
- **Limits**: very faint hairlines may be partly outside a box. I made no attempt at pitch or liquescence.

## Totals
- **test0**: 72 neumes + 22 other signs.
  - Signs: 7 F clefs, 6 C clefs, 4 custodes, 5 bar lines.
- **test1**: 79 neumes + 22 other signs.
  - Signs: 6 F clefs, 6 custodes, 10 bar lines.
- **test2**: 151 neumes + 28 other signs.
  - Signs: 7 C clefs, 7 F clefs, 5 flats, 8 bar lines, 1 unclear.
  - 8 boxes in total have `null` labels.

## Rerun
Requires Python 3 with `opencv-python`, `numpy`, `scipy` and `scikit-image`. The viewer check also needs `playwright` and Chrome.
```
unzip neume_scripts.zip                        # gives scripts/ (incl. scripts/viewer/template.html)
mkdir -p scans viewer && cp test0.png test1.jpg test2.png scans/ && cp scripts/viewer/template.html viewer/
python3 scripts/find_lines.py scans cache      # staff lines -> cache/*_staves.json
python3 scripts/extract.py scans cache         # candidates  -> cache/*_cands.json, *_labels.npy
python3 scripts/build_outputs.py               # -> Output/*_neumes.json (neumes + other signs)
python3 scripts/build_viewer.py                # -> viewer/index.html (+ viewer/img/)
python3 scripts/check_viewer.py                # optional: screenshots + console errors
# review helpers used during annotation:
python3 scripts/unused.py test2                # ink in staff bands not yet in a neume box
python3 scripts/contact_sheet.py test2         # tiles of those marks -> viz/sheet_*.png
python3 scripts/sign_sheet.py test2            # tiles of final sign boxes -> viz/signs_*.png
```
A clean rerun from the raw scans gave byte-identical JSON. `annotations.py` refers to candidate and component ids, and those ids are stable only while the settings in `extract.py` and `staff_config.json` stay the same.
