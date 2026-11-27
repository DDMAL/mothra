"""Score the saved Claude traces and populate the offline evaluation viewer."""
import argparse
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = {"strict": 0, "spacing-floor": 10}
FOLIOS = {
    "BodleianClarke29_55v": ("Bodleian, MS. Clarke 29", "55v"),
    "BodleianClarke29_56r": ("Bodleian, MS. Clarke 29", "56r"),
    "CH-Fco_Ms2_108v": ("Fribourg, Ms. 2", "108v"),
    "D-WIl_Hs2_466r": ("Riesencodex, Hs. 2", "466r"),
    "Ms-608_1v_copy": ("Paris, Ms-608", "1v"),
    "Ms_608_015v": ("Paris, Ms-608", "15v"),
}


def reference_boxes(label, width, height):
    data = np.loadtxt(label, ndmin=2)
    boxes = []
    for _, cx, cy, w, h in data:
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height])
    # The order of operations for score coordinates follows Hanwen's load_gt.
    cx, cy, w = data[:, 1] * width, data[:, 2] * height, data[:, 3] * width
    match_coords = np.stack([cx - w / 2, cx + w / 2, cy], 1)
    return boxes, match_coords


def pairs_for_review(gt, preds, min_spacing):
    """Expose the box index of each greedy match using the scorer's rules."""
    spacing = np.empty(len(gt))
    for index, y in enumerate(gt[:, 2]):
        distances = np.abs(gt[:, 2] - y)
        distinct = distances[distances > 1e-6]
        spacing[index] = max(distinct.min() if len(distinct) else 1e9, min_spacing)

    used = np.zeros(len(gt), dtype=bool)
    matches = {}
    for line_id, x0, x1, mean_y in preds:
        overlap = np.minimum(x1, gt[:, 1]) - np.maximum(x0, gt[:, 0])
        delta = np.abs(gt[:, 2] - mean_y)
        valid = ((overlap >= 0.3 * np.minimum(x1 - x0, gt[:, 1] - gt[:, 0]))
                 & (delta <= 0.3 * spacing) & ~used)
        if valid.any():
            chosen = int(np.where(valid)[0][np.argmin(delta[valid])])
            used[chosen] = True
            matches[line_id] = chosen
    return matches


def attach_staff_numbers(lines, config):
    staff = 0
    for column, (x0, x1, _, _) in enumerate(config["rois"], start=1):
        col_lines = [
            line for line in lines
            if x0 <= statistics.median(p[0] for p in line["points"]) <= x1
        ]
        col_lines.sort(key=lambda line: statistics.median(p[1] for p in line["points"]))
        previous = None
        for line in col_lines:
            y = statistics.median(p[1] for p in line["points"])
            if previous is None or y - previous > config["staff_gap"]:
                staff += 1
            line.update(staff=staff, col=column)
            previous = y
    for line in lines:
        if "staff" not in line:
            line.update(staff=0, col=1)
    return staff


def build(project):
    labels = project / "ground truth"
    prediction_dir = project / "output"
    official = {}
    for key, floor in SETTINGS.items():
        output = HERE / f"{key}.json"
        env = dict(os.environ, TOL="0.3", MIN_SP=str(floor), DEDUP="0")
        subprocess.run([sys.executable, str(HERE / "score_confetti.py"),
                        str(prediction_dir), str(output), "--labels", str(labels)],
                       env=env, check=True)
        official[key] = json.loads(output.read_text())

    config = runpy.run_path(str(project / "scripts" / "config.py"))
    by_setting = {
        key: {r["stem"]: r for r in data["pages"]} for key, data in official.items()
    }
    assert all(set(rows) == set(FOLIOS) for rows in by_setting.values())

    pages = []
    for stem, (org, folio) in FOLIOS.items():
        prediction = json.loads((prediction_dir / f"{stem}_lines.json").read_text())
        height, width = prediction["shape"]
        assert (project / "input" / f"{stem}.jpg").is_file()
        boxes, gt = reference_boxes(labels / f"{stem}.txt", width, height)
        lines = prediction["lines"]
        geometry = []
        for line in lines:
            points = np.asarray(line["points"], dtype=float)
            geometry.append((line["id"], points[:, 0].min(), points[:, 0].max(),
                             points[:, 1].mean()))
            line["status"] = line.pop("segment_status")

        modes = {}
        for key, floor in SETTINGS.items():
            row = by_setting[key][stem]
            matches = pairs_for_review(gt, geometry, floor)
            assert row["status"] == "ok" and row["n_gt"] == len(boxes)
            assert row["all"]["n_pred"] == len(lines) and row["all"]["tp"] == len(matches)
            modes[key] = dict(score=row["all"], pairs=matches)

        page_config = config["BASE"] | config["PAGES"][stem]
        staves = attach_staff_numbers(lines, page_config)
        pages.append(dict(name=stem, org=org, folio=folio, shape=prediction["shape"],
                          lines=lines, boxes=boxes, modes=modes, staves=staves,
                          columns=len(page_config["rois"])))

    payload = dict(pages=pages, pooled={k: v["summary"]["all"] for k, v in official.items()})
    (HERE / "review-data.js").write_text(
        "window.STAFFLINE_EVALUATION = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    build(parser.parse_args().project.resolve())
