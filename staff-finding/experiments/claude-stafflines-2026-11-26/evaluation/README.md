# Claude staff-line evaluation · 2026-11-26

Claude (Opus 5.5 Extra) traced staff lines on six original manuscript scans. This evaluation compares the six saved prediction JSON files with DDMAL's August 2026 ground-truth boxes. [Model version recorded in Mothra #278](https://github.com/DDMAL/mothra/issues/278#issuecomment-7206445271)

[Open the zoomable overlay](staffline-review.html). Magenta outlines show the ground-truth boxes, and dashed outlines mark boxes with no match. Use **Shade box interiors** to toggle the fill. By default, blue traces show visible ink and green traces show inferred positions. Clear **Use Claude’s visible/inferred colors** to show matched predictions in green and unmatched predictions in red. Switching between **Strict** and **10 px minimum spacing** updates the matches and scores. Hanwen's reported single-page examples appear below the score, with the input and any derived F1 values indicated. His pooled 31-page Paco results are available in the expandable section.

The transparent Paco staff layer sits directly over the original scan. Under **Background opacity**, adjust **Original scan** and **Paco staff layer** independently. The defaults are 55% for the original scan and 100% for Paco. Set either layer to 0% to view the other on its own. The viewer provides separate controls for zoom, pan, boxes, and traces. The local Paco PNGs belong in `input/paco/<page-stem>.png` and have the same dimensions as their original scans. The Claude traces and scores shown in the viewer come from the original scans. [Paco layers used for the August annotations](https://huggingface.co/datasets/DDMAL-lab/mothra-stafflines-groundtruth/tree/main/Separated%20staffline%20layer%20used%20for%20More%20more%20more%20stafflines%20ground%20truth)

## Six-page scores

| Setting | Matches | Unmatched predictions | Unmatched ground-truth boxes | Precision | Recall | Pooled Line F1 | Mean per-page F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict | 201 | 170 | 171 | 0.542 | 0.540 | 0.541 | 0.742 |
| 10 px minimum spacing | 341 | 30 | 31 | 0.919 | 0.917 | 0.918 | 0.925 |

Both settings score 371 predicted lines against 372 ground-truth boxes. The pooled scores combine counts across all six pages before calculating precision, recall, and F1.

| Page | Ground-truth boxes | Predicted lines | Strict matches | Strict F1 | Matches with floor | F1 with floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bodleian, MS. Clarke 29 55v | 20 | 20 | 20 | 1.000 | 20 | 1.000 |
| Bodleian, MS. Clarke 29 56r | 16 | 12 | 12 | 0.857 | 12 | 0.857 |
| Fribourg, Ms. 2 108v | 47 | 48 | 46 | 0.968 | 46 | 0.968 |
| Riesencodex, Hs. 2 466r | 157 | 159 | 54 | 0.342 | 152 | 0.962 |
| Paris, Ms-608 1v | 44 | 44 | 44 | 1.000 | 44 | 1.000 |
| Paris, Ms-608 15v | 88 | 88 | 25 | 0.284 | 67 | 0.761 |

All 140 additional matches come from 466r (+98) and 15v (+42). The scorer estimates line spacing from the closest ground-truth box in the vertical direction anywhere on the page. On two-column pages, boxes in different columns can sit at nearly the same height and narrow the tolerance to a few pixels or less. The horizontal-overlap check still limits which boxes can match a trace. A 10 px minimum line spacing sets a floor of 3 px on the vertical matching tolerance.

## Comparison on the same six original scans

Hanwen's heuristic was rerun with its default detection settings on the same six original scans. Both methods were scored against the same boxes with the same script under both matching settings. Hanwen's heuristic processed each full scan. Claude traced selected regions and adjusted its settings after inspecting individual pages. [Hanwen’s heuristic at commit 7e84fa1](https://github.com/DDMAL/mothra/tree/7e84fa1b22f29e70452ebac2513402e8ed042e8a/staff-finding/confetti)

| Method | Predicted lines | Strict matches | Strict F1 | Matches with floor | F1 with floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude | 371 | 201 | 0.541 | 341 | 0.918 |
| Hanwen’s heuristic, default settings | 3054 | 139 | 0.081 | 247 | 0.144 |

| Page | Claude, strict | Hanwen rerun, strict | Claude, with floor | Hanwen rerun, with floor |
| --- | ---: | ---: | ---: | ---: |
| Clarke 29 55v | 1.000 | 0.045 | 1.000 | 0.045 |
| Clarke 29 56r | 0.857 | 0.028 | 0.857 | 0.028 |
| Fribourg 108v | 0.968 | 0.048 | 0.968 | 0.048 |
| Riesencodex 466r | 0.342 | 0.104 | 0.962 | 0.271 |
| Ms-608 1v | 1.000 | 0.236 | 1.000 | 0.236 |
| Ms-608 15v | 0.284 | 0.103 | 0.761 | 0.325 |

During fragment classification and linking, the rerun skipped candidate fragments that could not satisfy the original geometric rules. It kept the matching formulas and merge order. A separate run on 108v with the original code produced byte-identical fragment and prediction JSON files. Both sets of scores count all predicted lines.

Apply the acceleration patch inside `staff-finding/confetti` at that commit. Run `run_pipeline.py` there with the six original JPGs as inputs. The rerun used `--staff-args=--no-overlay` to skip the first-stage diagnostic images. [Acceleration patch](hanwen-originals/acceleration.patch)

[Local rerun predictions](hanwen-originals/predictions/) · [Strict scoring JSON](hanwen-originals/strict.json) · [Spacing-floor scoring JSON](hanwen-originals/spacing-floor.json)

## Comparison with Hanwen's reported results

| Method | Input and number of pages | Strict Line F1 | Line F1 with 10 px minimum spacing |
| --- | --- | ---: | ---: |
| Claude | 6 original scans | 0.541 | 0.918 |
| Hanwen’s original heuristic | 31 pages, Paco staff layers | 0.602 | 0.702 |
| Hanwen’s heuristic, bridge 30 px | 31 pages, Paco staff layers | 0.673 | 0.815 |
| Hanwen’s heuristic, join dotted lines first | 31 pages, Paco staff layers | 0.693 | 0.824 |

Hanwen also tested the heuristic on the original scan of Clarke 29 55v and reported **F1 = 0.06** with 689 predictions. Claude scored **1.000** on that page under both settings, with all 20 predictions matched. The report leaves the parameters and tolerance for that single run unspecified. The 31-page reference uses a larger page set and Paco staff layers as inputs. [Hanwen’s report in #278](https://github.com/DDMAL/mothra/issues/278#issuecomment-7181072176)

## Data and reproduction

- Each original annotation ZIP contains JSON and YOLO TXT. Scoring reads `ground truth/<page-stem>.txt`, and the overlay converts the same boxes to original-image pixels. [Hugging Face August 2026 annotations](https://huggingface.co/datasets/DDMAL-lab/mothra-stafflines-groundtruth/tree/main/More%20more%20more%20stafflines%20ground%20truth%20%28August%202026%29)
- Scoring uses Hanwen's script at commit `7e84fa1`, Git blob `931e4f71e27acc2ebd78c7665c6aae084cb27c79`. Both runs use `TOL=0.3` and `DEDUP=0`, with `MIN_SP=0` for strict matching and `MIN_SP=10` for the spacing floor. To match a line, the scorer compares the mean y-coordinate of the predicted points with the box's center y-coordinate and requires at least 30% horizontal overlap relative to the shorter span. Line F1 counts matched lines. The overlay shows how closely a trace follows the ink along its length. [Original scoring script](https://github.com/DDMAL/mothra/blob/7e84fa1b22f29e70452ebac2513402e8ed042e8a/staff-finding/confetti/eval/score_confetti.py)
- The overlay uses saved coordinates and matches. It reads the six scans from `input/` one level above this directory. [Strict per-page JSON](strict.json) · [Spacing-floor per-page JSON](spacing-floor.json) · [Local overlay data](review-data.js)
- With NumPy installed, run `python3 build_review.py` from this directory to rescore the saved Claude predictions and rebuild the overlay data. The script reads the scans from `input/`, the labels from `ground truth/`, and the saved predictions from `output/`, all one level above this directory.
