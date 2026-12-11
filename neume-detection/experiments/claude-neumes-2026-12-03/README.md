# Claude neume detection experiment, December 3, 2026

This follows the [Mothra #278 staff-line experiment](https://github.com/DDMAL/mothra/issues/278#issuecomment-7209052086). Claude received three manuscript scans under generic filenames and a task prompt. The prompt left out the notation type and any neume reference table. Claude identified all three pages as Hufnagel.

| Input alias | Original input filename | Hugging Face folio | Neumes | Other signs |
| --- | --- | --- | ---: | ---: |
| `test0.png` | `NZ-Wt MSR-03 013r copy.png` | [NZ-Wt MSR-03 013r](https://huggingface.co/datasets/DDMAL-lab/All-Images/blob/main/all-images-used-for-mothra/NZ-Wt%20MSR-03%20013r.png) | 72 | 22 |
| `test1.jpg` | `Antiphonal_12v_hfngl copy 2.jpg` | [Antiphonal 12v](https://huggingface.co/datasets/DDMAL-lab/All-Images/blob/main/all-images-used-for-mothra/Antiphonal_12v_hfngl.jpg) | 79 | 22 |
| `test2.png` | `MS234 p.005.png` | [McGill MS 234 p.005](https://huggingface.co/datasets/DDMAL-lab/All-Images/blob/main/all-images-used-for-mothra/MS234%20p.005.png) | 151 | 28 |

The three JSON files in [Output](Output) are from the second pass. They include the original 302 neume boxes and 72 additional boxes for musical signs such as clefs, custodes, flats, and bar lines. Eight boxes have a `null` label. Each box uses the original image's pixel coordinates in `[x, y, width, height]` order with the origin at the upper left. These are Claude's predictions. Evaluation against labeled ground truth is pending. The viewer has no interval annotations.

## Evaluate the saved predictions

Run `python3 eval.py` from this directory. The script reads the predictions in
`Output/` and retrieves Gen's annotation JSONs from the pinned public sources
in [manifest.json](manifest.json). Local copies of those JSONs can be placed
beside the script for an offline run. Use `--predictions-dir PATH` for a new
set of prediction files.

The script pairs music-symbol boxes one-to-one at IoU ≥ 0.50. It reports
precision, recall, F1, and box accuracy (Jaccard) for each scan and for all
three scans pooled. The saved run has 246 matches, 128 unmatched predictions,
and 134 unmatched reference boxes.

Label accuracy uses matched boxes with human-verified names. The
[verified reference subset](verified_labels.json) covers 13 symbols.
The default compares basic names. Add `--label-mode interval` to include
numeric interval suffixes when comparing labels.

## Rerun

From this directory, extract [neume_scripts.zip](Output/neume_scripts.zip) with `unzip Output/neume_scripts.zip`. Place the three exact scans at the project root under the input aliases above. The Hugging Face links identify the corresponding folios. Use the checksums to confirm you have the exact inputs, then follow the commands in [process_notes.md](Output/process_notes.md#rerun) starting with `mkdir -p scans viewer`.

| Input alias | SHA-256 |
| --- | --- |
| `test0.png` | `0ec67d3d347b5bf1f51e8ba9c82bd4f9639bed3254b718ece002f031ff82c059` |
| `test1.jpg` | `e957aace6a657bfa923aaeb942902c008461546eb3aa45b1e859b1da4c06f8fb` |
| `test2.png` | `c6ee96c1fd54330a85041255869f601f32bee856341aaf868b98a3fa8fedbd23` |
