#!/usr/bin/env python3
"""Evaluate the three Claude music-symbol outputs against Gen's annotations."""

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

REFERENCE_DIR = Path(__file__).resolve().parent
MUSIC_CLASS_ID = 2

LABEL_ALIASES = {
    "c clef": "clef.c",
    "f clef": "clef.f",
    "clef.f2": "clef.f",
    "flat": "accidental.flat",
    "natural": "accidental.natural",
    "bar line": "divisio",
    "divisio.maior": "divisio",
    "divisio.maxima": "divisio",
}


@dataclass
class Counts:
    matched: int = 0
    extra: int = 0
    missed: int = 0
    correct_labels: int = 0
    scored_labels: int = 0

    def accumulate(self, page):
        self.matched += page.matched
        self.extra += page.extra
        self.missed += page.missed
        self.correct_labels += page.correct_labels
        self.scored_labels += page.scored_labels


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def read_reference(path, page):
    try:
        if path.is_file():
            contents = path.read_bytes()
        else:
            with urlopen(page["reference_url"], timeout=30) as response:
                contents = response.read()
        if hashlib.sha256(contents).hexdigest() != page["reference_sha256"]:
            raise ValueError("Gen annotation checksum differs from the pinned source")
        return json.loads(contents)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def read_boxes(records, path):
    boxes = []
    for record in records:
        box = record["bbox"]
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in box
            )
            or box[2] <= 0
            or box[3] <= 0
        ):
            raise ValueError(f"{path}: invalid bbox for ID {record.get('id')}")
        boxes.append(box)
    return boxes


def intersection_over_union(prediction, reference):
    px, py, pw, ph = prediction
    rx, ry, rw, rh = reference
    width = max(0, min(px + pw, rx + rw) - max(px, rx))
    height = max(0, min(py + ph, ry + rh) - max(py, ry))
    intersection = width * height
    return intersection / (pw * ph + rw * rh - intersection)


def match_boxes(predictions, references, threshold):
    """Find a maximum one-to-one matching of boxes passing the IoU threshold."""
    neighbors = []
    for prediction in predictions:
        overlaps = [
            (intersection_over_union(prediction, ref), index)
            for index, ref in enumerate(references)
        ]
        neighbors.append([
            index for overlap, index in sorted(overlaps, reverse=True)
            if overlap >= threshold
        ])

    prediction_by_reference = {}

    def augment(prediction_index, visited):
        for reference_index in neighbors[prediction_index]:
            if reference_index in visited:
                continue
            visited.add(reference_index)
            previous = prediction_by_reference.get(reference_index)
            if previous is None or augment(previous, visited):
                prediction_by_reference[reference_index] = prediction_index
                return True
        return False

    for prediction_index in range(len(predictions)):
        augment(prediction_index, set())
    return prediction_by_reference


def normalize_label(label, mode):
    if not label:
        return None
    label = label.strip().lower().removeprefix("neume.")
    label = LABEL_ALIASES.get(label, label)
    label = re.sub(r"^pes(?=\d|$)", "podatus", label)
    label = re.sub(r"^(clivis\d+)[ab]$", r"\1", label)
    if mode == "family":
        label = re.sub(r"^(clivis|podatus|torculus)\d+$", r"\1", label)
    return label


def evaluate_page(page, predictions_dir, labels, mode, iou):
    name = page["claude_input"]
    reference_path = REFERENCE_DIR / page["gen_annotations"]
    prediction_path = predictions_dir / f"{Path(name).stem}_neumes.json"
    reference = read_reference(reference_path, page)
    prediction = read_json(prediction_path)

    reference_dimensions = [reference["imageWidth"], reference["imageHeight"]]
    prediction_dimensions = [prediction["image_width"], prediction["image_height"]]
    if reference["imageName"] != page["source_annotation_image"]:
        raise ValueError(f"{reference_path}: unexpected source scan")
    if prediction["image_name"] != name:
        raise ValueError(f"{prediction_path}: expected image_name {name}")
    if reference_dimensions != page["dimensions"] or prediction_dimensions != reference_dimensions:
        raise ValueError(f"{name}: prediction and reference image sizes disagree")

    reference_records = [
        annotation for annotation in reference["annotations"]
        if annotation["classId"] == MUSIC_CLASS_ID
    ]
    prediction_records = prediction["predictions"]
    if len(reference_records) != page["class_2_boxes"]:
        raise ValueError(f"{reference_path}: unexpected number of Gen music-symbol boxes")
    unmatched_label_ids = labels.keys() - {row["id"] for row in reference_records}
    if unmatched_label_ids:
        raise ValueError(f"{name}: unknown reference IDs {', '.join(sorted(unmatched_label_ids))}")

    matches = match_boxes(
        read_boxes(prediction_records, prediction_path),
        read_boxes(reference_records, reference_path),
        iou,
    )
    counts = Counts(len(matches), len(prediction_records) - len(matches),
                    len(reference_records) - len(matches))

    for reference_index, prediction_index in matches.items():
        reference_id = reference_records[reference_index]["id"]
        expected = normalize_label(labels.get(reference_id), mode)
        if expected is not None:
            counts.scored_labels += 1
            predicted = normalize_label(prediction_records[prediction_index]["label"], mode)
            counts.correct_labels += predicted == expected
    return counts


def fraction(numerator, denominator):
    return f"{numerator / denominator:.3f}" if denominator else "n/a"


def print_scores(name, counts):
    matched, extra, missed = counts.matched, counts.extra, counts.missed
    accuracy = fraction(counts.correct_labels, counts.scored_labels)
    if counts.scored_labels:
        accuracy += f" ({counts.correct_labels}/{counts.scored_labels})"
    print(
        f"| {name} | {matched} | {extra} | {missed} | "
        f"{fraction(matched, matched + extra)} | "
        f"{fraction(matched, matched + missed)} | "
        f"{fraction(2 * matched, 2 * matched + extra + missed)} | "
        f"{fraction(matched, matched + extra + missed)} | {accuracy} |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path,
                        help="Folder with test0_neumes.json, test1_neumes.json and test2_neumes.json")
    parser.add_argument("--iou", type=float, default=0.50, help="Minimum IoU (default 0.50)")
    parser.add_argument("--reference-labels", type=Path,
                        default=REFERENCE_DIR / "verified_labels.json",
                        help="JSON file containing verified labels by image and Gen annotation ID")
    parser.add_argument("--label-mode", choices=("family", "interval"), default="family",
                        help="Compare name families, or names with interval suffixes")
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be greater than 0 and at most 1")

    try:
        manifest = read_json(REFERENCE_DIR / "manifest.json")
        predictions_dir = args.predictions_dir
        if predictions_dir is None:
            predictions_dir = REFERENCE_DIR / "Output"
        labels = read_json(args.reference_labels)["labels"]

        page_scores = []
        total = Counts()
        for page in manifest["three_prior_runs"]:
            name = page["claude_input"]
            counts = evaluate_page(
                page, predictions_dir, labels.get(name, {}), args.label_mode, args.iou,
            )
            page_scores.append((name, counts))
            total.accumulate(counts)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(f"Music-symbol boxes, IoU >= {args.iou:g}. Combined scores pool the three pages.")
    print("BBox accuracy uses Jaccard: matched / (matched + extra + missed).")
    print(f"Label accuracy ({args.label_mode}) uses matched boxes with verified labels only.")
    print(f"Verified reference labels available: {sum(len(row) for row in labels.values())}.")
    print("| Image | Matched | Extra | Missed | Precision | Recall | F1 | BBox accuracy | Label accuracy |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, counts in page_scores:
        print_scores(name, counts)
    print_scores("Combined", total)


if __name__ == "__main__":
    main()
