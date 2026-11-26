# Ground-truth placeholder

Put the staff-line ground truth here. It is private and not tracked in git (see `.gitignore` in this folder).

Expected layout:

    eval/gt/labels/<page stem>.txt     one file per page

Each line of a label file is YOLO format, normalised to the image the heuristic was run on:

    0 cx cy w h

One box per staff line (class id 0), drawn on the Paco staff layer. Boxes are thin and often cover only part of a line.
`<page stem>` must match the stem of `<stem>_lines.json` written by `run_pipeline.py`.

Source: August 2026 set, `DDMAL-lab/mothra-stafflines-groundtruth` (31 pages, 14 manuscripts); ask a lab member for access.
Any other directory can be used with `--labels DIR`.
