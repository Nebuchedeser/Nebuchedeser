"""Run python bottle.py for the study or python bottle.py view for the sliders."""

import sys
import math
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/juice_bottle"
METHODS = ["template", "edges", "edges_closed"]
LABELS = ["top", "bottom"]

# Coordinates are for the resized 400 x 800 photo, in x1, y1, x2, y2 order.
WINDOW = {"top": (68, 285, 332, 563), "bottom": (68, 478, 332, 750)}
SIZE = {"top": (134, 133), "bottom": (136, 65)}
CROPS = {
    "top": [("000.png", 113, 352, 252, 486),
            ("024.png", 125, 363, 263, 498),
            ("049.png", 128, 361, 266, 497)],
    "bottom": [("000.png", 116, 603, 256, 670)]
}

def read_photo(path):
    image = cv.imread(str(path))
    if image is None:
        raise OSError(f"Cannot open {path}")
    return cv.resize(image, (400, 800), interpolation=cv.INTER_AREA)

def find_neck(gray, threshold=36):
    neck = cv.GaussianBlur(gray[30:166, 70:330], (5, 5), 1)
    _, mask = cv.threshold(neck, threshold, 255, cv.THRESH_BINARY)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 9), np.uint8))

    # Average the left and right ends of each wide row near the neck.
    wide_rows = np.where(np.count_nonzero(mask, axis=1) >= 55)[0]
    first = wide_rows[0]
    centers = []
    for row in wide_rows:
        if row > first + 48:
            break
        columns = np.where(mask[row] > 0)[0]
        centers.append((columns[0] + columns[-1]) / 2)
    return 70 + float(np.median(centers)), 30 + int(first)

def half_size(image):
    return cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)

def rotate(patch, angle):
    height, width = patch.shape
    cx, cy = (width - 1) / 2, (height - 1) / 2
    matrix = cv.getRotationMatrix2D((cx, cy), -angle, 1)

    # Enlarge the canvas to keep all four corners after rotation.
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    w = math.ceil(width * cosine + height * sine)
    h = math.ceil(height * cosine + width * sine)
    matrix[0, 2] += (w - 1) / 2 - cx
    matrix[1, 2] += (h - 1) / 2 - cy

    rotated = cv.warpAffine(patch, matrix, (w, h))
    white = np.full(patch.shape, 255, np.uint8)
    mask = cv.warpAffine(white, matrix, (w, h))
    return rotated.astype(np.float32), (mask == 255).astype(np.uint8)

def make_templates():
    templates = {"top": [], "bottom": []}
    for label in LABELS:
        for name, x1, y1, x2, y2 in CROPS[label]:
            image = read_photo(DATA / "train/good" / name)
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            patch = half_size(gray[y1:y2, x1:x2])
            rotations = {}
            for angle in range(-180, 180, 5):
                rotations[angle] = rotate(patch, angle)
            templates[label].append(rotations)
    return templates

def wrap(angle, period):
    # A square outline repeats after 90 degrees. Printed artwork needs 360.
    half = period // 2
    return (angle + half) % period - half

def best_match(region, rotations, angles, best=None):
    for angle in angles:
        patch, mask = rotations[angle]
        scores = cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED, mask=mask)
        # Ignore invalid scores in uniform areas.
        scores[~np.isfinite(scores) | (scores > 1.01)] = -1
        _, score, _, (left, top) = cv.minMaxLoc(scores)
        score = min(1.0, score)
        if best is None or score > best["score"]:
            h, w = patch.shape
            best = {"x": left + (w - 1) / 2, "y": top + (h - 1) / 2,
                    "angle": angle, "score": score}
    return best

def template_match(gray, label, templates):
    x1, y1, x2, y2 = WINDOW[label]
    region = half_size(gray[y1:y2, x1:x2]).astype(np.float32)
    winner = None
    for rotations in templates[label]:
        coarse = best_match(region, rotations, range(-180, 180, 15))
        nearby = [wrap(coarse["angle"] + step, 360) for step in (-10, -5, 5, 10)]
        match = best_match(region, rotations, nearby, coarse)
        if winner is None or match["score"] > winner["score"]:
            winner = match
            h, w = rotations[0][0].shape

    # Convert the winning center back to the full working image.
    winner["x"] = x1 + 2 * winner["x"]
    winner["y"] = y1 + 2 * winner["y"]
    center = (winner["x"], winner["y"])
    winner["box"] = cv.boxPoints((center, (2 * w, 2 * h), winner["angle"]))
    return winner

def edge_map(gray, low=22, high=65):
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    return cv.Canny(smooth, low, high, L2gradient=True)

def find_rectangle(edges, label):
    x1, y1, x2, y2 = WINDOW[label]
    region = edges[y1:y2, x1:x2]
    width, height = SIZE[label]
    count, labels, stats, _ = cv.connectedComponentsWithStats(region, connectivity=8)
    best = None
    for i in range(1, count):
        _, _, w, h, pixels = stats[i]
        if pixels < 75 or min(w, h) < 0.35 * height:
            continue

        rows, cols = np.where(labels == i)
        points = np.column_stack((cols + x1, rows + y1)).astype(np.float32)
        center, (a, b), angle = cv.minAreaRect(points)
        if a < b:
            a, b = b, a
            angle += 90

        # Compare the long and short sides with the usual label dimensions.
        if not (0.65 * width <= a <= 1.30 * width):
            continue
        if not (0.57 * height <= b <= 1.37 * height):
            continue
        coverage = cv.contourArea(cv.convexHull(points)) / (a * b)
        if coverage < 0.59:
            continue

        # The printed border sits inside the paper. We chose 94% as a rough fit.
        size_error = abs(a / width - 0.94) + abs(b / height - 0.94)
        score = coverage - 0.7 * size_error
        if best is None or score > best["score"]:
            box = cv.boxPoints((center, (a, b), angle))
            best = {"x": center[0], "y": center[1], "angle": angle, "score": score, "box": box}
    return best

def detect(image, templates, low=22, high=65):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    neck = find_neck(gray)
    edges = edge_map(gray, low, high)
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    found = {"template": {}, "edges": {}, "edges_closed": {}}
    for label in LABELS:
        found["template"][label] = template_match(gray, label, templates)
        found["edges"][label] = find_rectangle(edges, label)
        found["edges_closed"][label] = find_rectangle(closed, label)
    return neck, found, edges

def classify(d, neck, limits):
    if d is None or d["score"] < limits["score_min"]:
        return ["missing"]
    dx = d["x"] - neck[0] - limits["x_from_bottle"]
    dy = d["y"] - neck[1] - limits["y_from_bottle"]
    angle = wrap(d["angle"] - limits["angle"], limits["period"])
    faults = []
    if abs(dx) > limits["dx_max"] or abs(dy) > limits["dy_max"]:
        faults.append("misplaced")
    if abs(angle) > limits["angle_max"]:
        faults.append("rotated")
    return faults

if __name__ == "__main__":
    cv.setNumThreads(1)
    if "view" in sys.argv:
        from viewer import viewer
        viewer(make_templates())
    else:
        from study import experiment
        experiment(make_templates())
