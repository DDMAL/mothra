# Claude staff-line tracing process notes

Claude Cowork recorded this workflow on 2026-11-26 (America/Toronto). The commands below use paths relative to this experiment directory. [Model version recorded in Mothra #278](https://github.com/DDMAL/mothra/issues/278#issuecomment-7206445271)

## First pass on the original scans

Claude received six original JPEGs. It saved one `output/<scan>_lines.json` file per scan. Each file records the image shape as `[height, width]` and each trace as points in original-image pixels, ordered left to right. Each segment is labeled `visible` or `inferred`. The first interactive Artifact displayed those same traces over the scans.

| Scan | Image size (W × H) | Target area | Staves | Traces |
| --- | ---: | --- | ---: | ---: |
| `BodleianClarke29_55v` | 3676 × 4000 | Left page of the opening | 5 | 20 |
| `BodleianClarke29_56r` | 3676 × 4000 | Right page of the opening | 3 | 12 |
| `CH-Fco_Ms2_108v` | 4872 × 6496 | Single page | 12 | 48 |
| `D-WIl_Hs2_466r` | 2000 × 3000 | Single page, two columns | 36 | 159 |
| `Ms_608_015v` | 2675 × 3941 | Single page, two columns | 22 | 88 |
| `Ms-608_1v_copy` | 2647 × 3951 | Music in the left column | 11 | 44 |

Claude developed the detector and checked the overlays in its Cowork cloud workspace with Python, NumPy, SciPy, and OpenCV. It used Playwright and Chromium to check the viewer. According to the run log, a second cloud run and a rerun in the Cowork Linux VM reproduced the six trace JSONs byte for byte.

## How Claude traced the lines

1. Claude made 1400-pixel previews and inspected zoomed crops to choose the target page or column and examine the ink, line spacing, and layout. It measured vertical profiles to estimate staff-line spacing and thickness.
2. It prototyped on Clarke 29 55v. The first detector found 20 lines, but some traces followed red rubric strokes and picked up the red Q initial. Claude reviewed the overlays and refined the rules.
3. The final Python detector used pixel color or darkness to find ink, then searched overlapping vertical strips for likely staff-line positions. It linked candidates from left to right and refined the centerline one image column at a time. It grouped nearby lines into staves.
4. The detector checked whether the trace stood out against bands immediately above and below it. It marked segments that passed the contrast test as visible. It used the surrounding line shape to fill gaps and, for longer hidden segments, could follow a neighboring line from the same staff. Faint ink can also fall below the visibility threshold and be marked as inferred.
5. Claude reviewed the results one page at a time and recorded page-specific settings and corrections. The final schema check verified the image shape, unique integer IDs, increasing x-coordinates, in-bounds points, and one label per segment. The run log leaves the exact order of some smaller tuning changes uncertain. [Detector](../scripts/staffline_trace.py) · [Page settings](../scripts/config.py) · [Validation script](../scripts/validate.py)

## Page-specific judgment calls

- **Clarke 29 55v and 56r.** On the facing-page scans, Claude traced the target page listed above. It excluded a lone red ruling under the last text line on 55v and another under “Sanctus” on 56r. It traced through initials or rubrics where the staff appeared to continue underneath.
- **Fribourg 108v.** Claude added four exclusion regions for the S and A initials, the margin cue, and the rubric that replaces the right part of staff 7. It removed one duplicate trace in the last staff. The traces near the large A and the bowed lower staves were among the less certain results.
- **Riesencodex 466r.** Claude used the inked grid and the short extra red lines as staff lines. It masked faint text ruling, removed four spurious detections, kept one faint grid line, marked the part under an O initial as inferred, and shortened one red trace to its visible endpoint.
- **Ms-608 1v and 15v.** Claude ignored show-through from the opposite side of the leaf. On 1v it confined tracing to the music in the left column.

## Follow-up with ground-truth boxes

After the traces were saved, Claude built a second Artifact with a toggleable box layer. It read the boxes from the JSON in the six annotation archives, checked the image dimensions against the scans, and verified the box coordinates against the YOLO TXT exports. The second viewer used the saved trace coordinates.

Claude also made a quick check that counted a box if a trace ran inside it for more than 80% of its width. Under that check, 55v, 15v, and 1v each had a trace for every box. On 56r, four boxes had no trace. They covered the red ruling under “Sanctus” and three instances of dark text ruling that Claude had excluded. The Line F1 evaluation uses Hanwen's separate matching rule. [Evaluation and scoring settings](README.md)

## Reproduce the traces

From the experiment directory, use Python 3 with NumPy, SciPy, and OpenCV installed. Put the six JPEGs in `input/`, then run:

```bash
python3 scripts/staffline_trace.py --input input --output output
python3 scripts/validate.py output input
```

The detector also accepts `--pages D-WIl_Hs2_466r` to process just that scan. For the ground-truth comparison and overlay, see the [evaluation README](README.md).
