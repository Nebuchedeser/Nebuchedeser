"""Optional comparison. Run python thresholds.py to write neck_comparison.csv."""
import csv
import json
import cv2 as cv
from bottle import DATA, ROOT, METHODS, read_photo, find_neck, detect, make_templates
from study import inspect, summary

def neck_images(gray):
    crop = cv.GaussianBlur(gray[30:166, 70:330], (5, 5), 1)
    _, fixed = cv.threshold(crop, 36, 255, cv.THRESH_BINARY)
    level, automatic = cv.threshold(crop, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return crop, fixed, automatic, int(level)

def compare():
    templates = make_templates()
    limits = json.loads((ROOT / "results/calibration.json").read_text())["thresholds"]
    with (ROOT / "results/test_predictions.csv").open() as file:
        original = list(csv.DictReader(file))

    rows = []
    for item in original:
        image = read_photo(DATA / "test" / (item["id"] + ".png"))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        _, fixed, automatic, level = neck_images(gray)
        neck, found, _ = detect(image, templates)
        new_neck = find_neck(gray, level)
        # Reuse the same label candidates and limits. Only the neck reference changes.
        prediction = inspect(new_neck, found, limits)
        row = {"id": item["id"], "split": item["split"], "truth": item["truth"],
               "otsu": level, "pixels_changed": int((fixed != automatic).sum()),
               "fixed_x": neck[0], "fixed_y": neck[1],
               "otsu_x": new_neck[0], "otsu_y": new_neck[1]}
        for method in METHODS:
            row["fixed_" + method] = item[method]
        row.update(prediction)
        rows.append(row)

    with (ROOT / "neck_comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Otsu neck reference with the original limits")
    summary(rows)

if __name__ == "__main__":
    cv.setNumThreads(1)
    compare()
