"""Calibrate with normal bottles, then score the test photos."""
import csv
import json
import cv2 as cv
import numpy as np
from bottle import ROOT, DATA, METHODS, LABELS, classify, detect, read_photo, wrap

FAULTS = ["missing", "misplaced", "rotated"]

def calibrate(examples, method, label):
    period = 360
    if method != "template":
        period = 90 if label == "top" else 180

    measurements = []
    for neck, found in examples:
        d = found[method][label]
        if d is not None:
            x = d["x"] - neck[0]
            y = d["y"] - neck[1]
            measurements.append([x, y, wrap(d["angle"], period), d["score"]])

    # Keep candidates near the usual position and close to upright.
    x, y, angle, score = np.array(measurements).T
    near_x = abs(x - np.median(x)) <= 35
    near_y = abs(y - np.median(y)) <= 35
    upright = abs(angle) <= 22
    keep = near_x & near_y & upright

    # Use the middle of the retained examples as the reference.
    cx = np.median(x[keep])
    cy = np.median(y[keep])
    tilt = np.median(angle[keep])

    # Allow a small margin beyond the usual variation.
    gap = 0.09 if method == "template" else 0.13
    minimum_angle = 10 if method == "template" else 7
    minimum_score = np.percentile(score[keep], 5) - gap
    dx = np.percentile(abs(x[keep] - cx), 97) + 2
    dy = np.percentile(abs(y[keep] - cy), 97) + 2
    da = np.percentile(abs(wrap(angle[keep] - tilt, period)), 97) + 2
    return {
        "x_from_bottle": cx, "y_from_bottle": cy, "angle": tilt, "period": period,
        "score_min": round(float(minimum_score), 6),
        "dx_max": round(float(max(10, dx)), 3),
        "dy_max": round(float(max(11, dy)), 3),
        "angle_max": round(float(max(minimum_angle, da)), 3),
        "candidates": len(measurements), "used": int(keep.sum())
    }

def inspect(neck, found, limits):
    result = {}
    for method in METHODS:
        combined = []
        result[method] = ""  # Put the bottle result before its two labels in the CSV.
        for label in LABELS:
            faults = classify(found[method][label], neck, limits[method][label])
            result[method + "_" + label] = "|".join(faults)
            combined.extend(faults)
        result[method] = "|".join(name for name in FAULTS if name in combined)
    return result

def ground_truth(path, names):
    # Only the evaluation uses the annotated masks.
    folder = DATA / "ground_truth" / path.parent.name / path.stem
    codes = set()
    for file in folder.glob("*.png"):
        mask = cv.imread(str(file), cv.IMREAD_UNCHANGED)
        codes.update(np.unique(mask))
    subtypes = sorted(names[code] for code in codes if code != 0)
    faults = []
    if "missing_top_label" in subtypes or "missing_bottom_label" in subtypes:
        faults.append("missing")
    if "misplaced_label_top" in subtypes or "misplaced_label_bottom" in subtypes:
        faults.append("misplaced")
    if "rotated_label" in subtypes:
        faults.append("rotated")
    return "|".join(subtypes), "|".join(faults)

def rate(title, hits, total):
    print(f"{title:20} {hits}/{total}  {hits / total:.1%}")

def summary(rows):
    targets = [row for row in rows if row["truth"]]
    normal = [row for row in rows if row["split"] == "good"]
    others = [row for row in rows if row["split"] != "good" and not row["truth"]]
    for method in METHODS:
        print("\n" + method)
        for fault in FAULTS:
            cases = [row for row in targets if fault in row["truth"]]
            hits = sum(fault in row[method] for row in cases)
            rate(fault, hits, len(cases))
        rate("Targets flagged", sum(bool(r[method]) for r in targets), len(targets))
        rate("Exact fault set", sum(r[method] == r["truth"] for r in targets), len(targets))
        rate("Normal false alarms", sum(bool(r[method]) for r in normal), len(normal))
        bottom = sum(bool(r[method + "_bottom"]) for r in normal)
        print("  Of these, lower label flagged:", bottom)
        rate("Other faults flagged", sum(bool(r[method]) for r in others), len(others))

def experiment(templates):
    print("Finding the limits from normal validation bottles...")
    examples = []
    for path in sorted((DATA / "validation/good").glob("*.png")):
        neck, found, _ = detect(read_photo(path), templates)
        examples.append((neck, found))
    limits = {}
    for method in METHODS:
        limits[method] = {}
        for label in LABELS:
            limits[method][label] = calibrate(examples, method, label)

    print("Checking the test bottles...")
    config = json.loads((DATA / "defects_config.json").read_text())
    names = {item["pixel_value"]: item["defect_name"] for item in config}
    rows = []
    for path in sorted((DATA / "test").glob("*/*.png")):
        neck, found, _ = detect(read_photo(path), templates)
        prediction = inspect(neck, found, limits)
        subtypes, truth = ground_truth(path, names)
        split = path.parent.name
        row = {"id": split + "/" + path.stem, "split": split, "subtypes": subtypes, "truth": truth}
        row.update(prediction)
        rows.append(row)
        if len(rows) % 50 == 0:
            print(len(rows), "photos checked")

    with (ROOT / "bottle_predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary(rows)
