"""Show a test photo with Canny, template and neck threshold controls."""
import json
import cv2 as cv
import numpy as np
from bottle import ROOT, DATA, METHODS, LABELS, WINDOW, SIZE
from bottle import read_photo, detect, half_size, classify
from thresholds import neck_images

def measurement_row(name, d, expected_y, rule, faults):
    # A weak match gets a score, but its position does not decide the verdict.
    score = "--" if d is None else f"{d['score']:.3f}"
    actual = shift = "--"
    if "missing" not in faults:
        actual = f"{d['y']:.1f}"
        shift = f"{d['y'] - expected_y:+.1f}"
    return [name, score, f"{rule['score_min']:.3f}", f"{expected_y:.1f}", actual,
            shift, f"{rule['dy_max']:.1f}", " + ".join(faults) or "ok"]

def preview(path, templates, limits, low=22, high=65, minimum=0):
    image = read_photo(path)
    neck, found, edges = detect(image, templates, low, high)
    windows = image.copy()
    cv.drawMarker(windows, (round(neck[0]), neck[1]), (60, 70, 255), cv.MARKER_CROSS, 30, 5)
    cyan = (255, 220, 40)
    for label, color in zip(LABELS, [cyan, (20, 180, 255)]):
        x1, y1, x2, y2 = WINDOW[label]
        cv.rectangle(windows, (x1, y1), (x2, y2), color, 3)

    panels = [image, windows, cv.cvtColor(edges, cv.COLOR_GRAY2BGR)]
    rows = [["Method / label", "Score", "Min score", "Expected Y", "Found Y",
             "Y shift", "Y limit", "Decision"]]
    names = ["Template", "Canny", "Closing"]
    for method, name in zip(METHODS, names):
        panel = image.copy()
        for label in LABELS:
            rule = limits[method][label]
            if method == "template" and minimum > 0:
                rule = rule.copy()
                rule["score_min"] = minimum / 100
            d = found[method][label]
            faults = classify(d, neck, rule)
            center = (neck[0] + rule["x_from_bottle"], neck[1] + rule["y_from_bottle"])
            rows.append(measurement_row(name + " " + label, d, center[1], rule, faults))
            expected = cv.boxPoints((center, SIZE[label], rule["angle"]))
            cv.polylines(panel, [expected.astype(int)], True, cyan, 3)
            if "missing" not in faults:
                color = (75, 75, 255) if faults else (90, 225, 75)
                cv.polylines(panel, [d["box"].astype(int)], True, color, 5)
        panels.append(panel)

    titles = [path.stem + "  " + path.parent.name.replace("_anomalies", ""),
              "Neck + windows", f"Canny {low} / {high}", "Template", "Canny boxes", "After closing"]
    strip = np.hstack([half_size(panel) for panel in panels])
    strip = cv.copyMakeBorder(strip, 35, 183, 0, 0, cv.BORDER_CONSTANT, value=(69, 39, 16))
    for i, title in enumerate(titles):
        cv.putText(strip, title, (i * 200 + 9, 24), cv.FONT_HERSHEY_SIMPLEX, 0.56,
                   (255, 255, 255), 1, cv.LINE_AA)

    # All heights and shifts are in pixels of the 400 x 800 working image.
    columns = [10, 201, 305, 433, 577, 710, 825, 939]
    for i, row in enumerate(rows):
        color = (255, 255, 255) if i else (255, 217, 134)
        for x, text in zip(columns, row):
            cv.putText(strip, text, (x, 456 + i * 25), cv.FONT_HERSHEY_SIMPLEX,
                       0.54, color, 1, cv.LINE_AA)
    return strip

def histogram_view(path):
    gray = cv.cvtColor(read_photo(path), cv.COLOR_BGR2GRAY)
    crop, fixed, automatic, level = neck_images(gray)
    screen = np.full((618, 1200, 3), (69, 39, 16), np.uint8)
    white, blue, orange = (255, 255, 255), (255, 220, 40), (20, 180, 255)

    def text(message, x, y, color=white):
        cv.putText(screen, message, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv.LINE_AA)

    text("Neck crop  /  " + path.parent.name.replace("_anomalies", "") + " " + path.stem, 30, 35)
    text("Fixed threshold  36", 420, 35, blue)
    text(f"Otsu threshold  {level}", 810, 35, orange)
    for x, image in zip([30, 420, 810], [crop, fixed, automatic]):
        panel = cv.resize(image, (360, 188), interpolation=cv.INTER_NEAREST)
        screen[55:243, x:x+360] = cv.cvtColor(panel, cv.COLOR_GRAY2BGR)

    counts = cv.calcHist([crop], [0], None, [256], [0, 256]).ravel()
    text(f"Pixel counts (square root scale)  /  peak {int(counts.max())}", 30, 292)
    text(f"{int((fixed != automatic).sum())} pixels differ before closing", 705, 292)
    for value, count in enumerate(counts):
        x = 90 + 4 * value
        height = int(175 * np.sqrt(count / counts.max()))
        cv.rectangle(screen, (x - 1, 505), (x + 1, 505 - height), (216, 168, 126), -1)
    for value, color in [(36, blue), (level, orange)]:
        x = 90 + 4 * value
        cv.line(screen, (x, 320), (x, 505), color, 2)
    for value in [0, 64, 128, 192, 255]:
        text(str(value), 80 + 4 * value, 536)
    text("Dark", 80, 570)
    text("Bright", 1065, 570)
    text("White pixels are above the threshold.    Press h to return to the label checks.", 195, 586)
    return screen

def nothing(value):
    pass

def viewer(templates):
    paths = sorted((DATA / "test").glob("*/*.png"))
    limits = json.loads((ROOT / "results/calibration.json").read_text())["thresholds"]
    window = "Bottle inspection   |   h histogram   r reset   q quit"
    cv.namedWindow(window)
    cv.createTrackbar("Photo", window, 0, len(paths) - 1, nothing)
    cv.createTrackbar("Canny low", window, 22, 255, nothing)
    cv.createTrackbar("Canny high", window, 65, 255, nothing)
    cv.createTrackbar("Template %", window, 0, 100, nothing)
    show_histogram = False
    previous = None
    while True:
        photo = cv.getTrackbarPos("Photo", window)
        low = cv.getTrackbarPos("Canny low", window)
        high = cv.getTrackbarPos("Canny high", window)
        minimum = cv.getTrackbarPos("Template %", window)
        settings = (photo, low, high, minimum, show_histogram)
        if previous != settings:
            if show_histogram:
                panel = histogram_view(paths[photo])
            else:
                panel = preview(paths[photo], templates, limits, low, high, minimum)
            cv.imshow(window, panel)
            previous = settings
        key = cv.waitKey(30)
        if key == ord("q") or key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("h"):
            show_histogram = not show_histogram
        if key == ord("r"):
            show_histogram = False
            cv.setTrackbarPos("Template %", window, 0)
            cv.setTrackbarPos("Canny low", window, 22)
            cv.setTrackbarPos("Canny high", window, 65)
    cv.destroyAllWindows()
