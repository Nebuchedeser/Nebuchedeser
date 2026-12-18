"""Run python fruit.py for the experiment or python fruit.py view for the sliders."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
METHODS = ["whole_image", "fruit_only", "fruit_and_patches", "border_only"]
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)
K7 = np.ones((7, 7), np.uint8)


def read_photo(name):
    image = cv.imread(str(DATA / name))
    if image is None:
        raise OSError(f"Cannot open {name}")

    # Keep the proportions and make the longer side 320 pixels.
    height, width = image.shape[:2]
    scale = 320 / max(height, width)
    size = (round(width * scale), round(height * scale))
    if scale < 1:
        return cv.resize(image, size, interpolation=cv.INTER_AREA)
    return cv.resize(image, size, interpolation=cv.INTER_LINEAR)


def border(shape, fraction):
    width = max(1, round(fraction * min(shape)))
    band = np.ones(shape, bool)
    band[width:-width, width:-width] = False
    return band


def ellipse(shape):
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    # Each radius is 38% of the matching side, so the oval spans 76%.
    axes = (round(0.38 * w), round(0.38 * h))
    cv.ellipse(mask, (w // 2, h // 2), axes, 0, 0, 360, 1, -1)
    return mask


def background_distance(lab):
    # Take three samples per side from the outer 6% of the image.
    width = max(2, round(0.06 * min(lab.shape[:2])))
    parts = []
    for strip in [lab[:width], lab[-width:]]:
        parts.extend(np.array_split(strip, 3, axis=1))
    for strip in [lab[:, :width], lab[:, -width:]]:
        parts.extend(np.array_split(strip, 3, axis=0))

    smooth = cv.GaussianBlur(lab, (5, 5), 1).astype(np.float32)
    distance = np.full(lab.shape[:2], 255, np.float32)
    for part in parts:
        color = np.median(part.reshape(-1, 3), axis=0).astype(np.float32)
        difference = smooth - color
        difference[:, :, 0] *= 0.60  # Reduce the effect of changes in lighting.
        color_distance = np.linalg.norm(difference, axis=2)
        distance = np.minimum(distance, color_distance)
    return np.rint(distance).astype(np.uint8)


def segment(lab, threshold=0):
    distance = background_distance(lab)
    if threshold == 0:
        level, _ = cv.threshold(distance, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
        # Limit extreme Otsu values. A manual slider setting bypasses this limit.
        threshold = int(np.clip(level, 12, 45))

    # Opening removes small specks. Closing joins nearby regions.
    raw = (distance > threshold).astype(np.uint8)
    clean = cv.morphologyEx(raw, cv.MORPH_OPEN, K3)
    clean = cv.morphologyEx(clean, cv.MORPH_CLOSE, K7)
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(clean, contours, -1, 1, cv.FILLED)

    # Ignore tiny objects and regions that fill almost the whole photo.
    height, width = raw.shape
    outer_strip = border(raw.shape, 0.05)
    count, labels, stats, centers = cv.connectedComponentsWithStats(clean)
    best_score = -np.inf
    chosen = 0
    for i in range(1, count):
        area = stats[i, cv.CC_STAT_AREA] / (height * width)
        if area < 0.10 or area > 0.90:
            continue

        x, y = centers[i]
        dx = (x - width / 2) / width
        dy = (y - height / 2) / height
        distance_from_center = np.sqrt(dx**2 + dy**2)
        border_contact = np.mean(labels[outer_strip] == i)
        if distance_from_center >= 0.27 or border_contact >= 0.65:
            continue

        # We give distance from the center a larger penalty than border contact.
        score = area - 1.20 * distance_from_center - 0.45 * border_contact
        if score > best_score:
            chosen = i
            best_score = score

    if chosen == 0:
        return ellipse(raw.shape), True, raw, clean, threshold
    mask = (labels == chosen).astype(np.uint8)
    return mask, False, raw, clean, threshold


def dark_patches(gray, mask):
    # Average nearby fruit pixels only, so the background cannot darken the edge.
    weight = mask.astype(np.float32)
    total = cv.GaussianBlur(gray * weight, (0, 0), 9)
    amount = cv.GaussianBlur(weight, (0, 0), 9)
    local_average = total / np.maximum(amount, 0.0001)
    darkness = np.maximum(0, local_average - gray)

    inside = cv.erode(mask, K5, borderType=cv.BORDER_CONSTANT, borderValue=0)
    if not inside.any():
        inside = mask
    # Require at least 12 gray levels of contrast, more on uneven skin.
    typical_darkness = float(np.median(darkness[inside > 0]))
    threshold = max(12, 2.5 * typical_darkness)
    spots = inside * (darkness >= threshold)
    spots = cv.morphologyEx(spots, cv.MORPH_OPEN, K3)

    count, labels, stats, _ = cv.connectedComponentsWithStats(spots)
    fruit_area = int(mask.sum())
    minimum_area = max(8, 0.00055 * fruit_area)
    keep = []
    for i in range(1, count):
        patch_area = stats[i, cv.CC_STAT_AREA]
        if patch_area >= minimum_area:
            keep.append(i)

    selected = np.isin(labels, keep)
    if not keep:
        return selected, [0, 0, 0, 0]

    patch_fraction = selected.sum() / fruit_area
    largest_fraction = stats[keep, cv.CC_STAT_AREA].max() / fruit_area
    log_count = np.log1p(len(keep))
    mean_darkness = float(darkness[selected].mean() / 255)
    return selected, [patch_fraction, largest_fraction, log_count, mean_darkness]


def texture(gray, low=40, high=100):
    smooth = cv.GaussianBlur(gray, (5, 5), 1)
    edges = cv.Canny(smooth, low, high, L2gradient=True)
    return edges, cv.absdiff(gray, smooth)


def describe_region(lab, gray, edges, detail, region):
    # Each Lab channel contributes a histogram, its average and its spread.
    values = []
    bins = [16, 12, 12]
    for channel in range(3):
        pixels = lab[:, :, channel][region]
        histogram, _ = np.histogram(pixels, bins=bins[channel], range=(0, 256))
        values.extend(histogram / pixels.size)
        values.append(pixels.mean() / 255)
        values.append(pixels.std() / 255)

    # These four measurements bring the total to 50.
    edge_fraction = (edges[region] > 0).mean()
    values.append(edge_fraction)
    values.append(detail[region].mean() / 255)
    values.append(detail[region].std() / 255)
    values.append(gray[region].mean() / 255)
    return values


def features(image):
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask, fallback, _, _, _ = segment(lab)
    edges, detail = texture(gray)
    _, patches = dark_patches(gray, mask)

    all_pixels = np.ones(gray.shape, bool)
    fruit_pixels = mask > 0
    border_pixels = border(gray.shape, 0.12)
    whole = describe_region(lab, gray, edges, detail, all_pixels)
    fruit = describe_region(lab, gray, edges, detail, fruit_pixels)
    outer = describe_region(lab, gray, edges, detail, border_pixels)
    measurements = {
        "whole_image": whole,
        "fruit_only": fruit,
        "fruit_and_patches": fruit + patches,
        "border_only": outer
    }
    return measurements, fallback


def fit(train, validation, method):
    # Learn the scale from training photos and reuse it for validation and testing.
    scaler = StandardScaler()
    x_train = scaler.fit_transform([row[method] for row in train])
    y_train = [row["target"] for row in train]
    x_val = scaler.transform([row[method] for row in validation])
    y_val = [row["target"] for row in validation]

    # Smaller C limits the size of the weights.
    best_score = -1
    for c in [0.03, 0.1, 0.3, 1, 3, 10]:
        model = LogisticRegression(C=c, max_iter=1500, class_weight="balanced")
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        score = balanced_accuracy_score(y_val, predictions)
        if score > best_score:
            best_score = score
            best_model = model
    return scaler, best_model


def summary(rows):
    actual = np.array([row["target"] for row in rows])
    correct = {}
    for method in METHODS:
        predicted = np.array([row[method] >= 0.5 for row in rows])
        tn, fp, fn, tp = confusion_matrix(actual, predicted).ravel()
        accuracy = balanced_accuracy_score(actual, predicted)
        f1 = f1_score(actual, predicted, average="macro")
        print(f"{method:19}  BA {accuracy:.1%}   F1 {f1:.1%}   found {tp}   false alarms {fp}")
        correct[method] = predicted == actual
    confidence_intervals(rows, correct)


def confidence_intervals(rows, correct):
    # The test set has 44 different photos per group. Resample within each group.
    groups = sorted({row["group"] for row in rows})
    blocks = []
    for group in groups:
        positions = []
        for i, row in enumerate(rows):
            if row["group"] == group:
                positions.append(i)
        blocks.append(positions)

    rng = np.random.default_rng(20261208)
    draws = []
    for _ in range(1000):
        indices = []
        for block in blocks:
            sample = rng.choice(block, size=len(block), replace=True)
            indices.extend(sample)

        # Compare all three methods on exactly the same sampled photos.
        whole = correct["whole_image"][indices].mean()
        fruit = correct["fruit_only"][indices].mean()
        patches = correct["fruit_and_patches"][indices].mean()
        draws.append([fruit - whole, patches - fruit])

    limits = np.percentile(draws, [2.5, 97.5], axis=0)
    comparisons = ["Fruit minus whole", "Patches minus fruit"]
    for i, name in enumerate(comparisons):
        low, high = limits[:, i]
        print(f"{name}: {100*low:.1f} to {100*high:.1f} percentage points (95%)")


def experiment(records):
    # Only the test set gets extra versions. The training images stay unchanged.
    samples = []
    brightness = np.arange(256) / 255
    gamma = np.rint(255 * brightness**1.6).astype(np.uint8)
    for number, row in enumerate(records, 1):
        if number % 100 == 0:
            print("Reading", number, "of", len(records))
        image = read_photo(row["local"])
        versions = {"original": image}
        if row["split"] == "test":
            versions["dimmed"] = cv.LUT(image, gamma)
            versions["blurred"] = cv.GaussianBlur(image, (0, 0), 2.3)
        for condition, photo in versions.items():
            vectors, fallback = features(photo)
            sample = row.copy()
            sample.update(vectors)
            sample["condition"] = condition
            sample["fallback"] = fallback
            samples.append(sample)

    # Fit one classifier per fruit type and measurement method.
    for fruit in ["Apple", "Orange"]:
        photos = [row for row in samples if row["fruit"] == fruit]
        train = [row for row in photos if row["split"] == "train"]
        validation = [row for row in photos if row["split"] == "validation"]
        test = [row for row in photos if row["split"] == "test"]
        for method in METHODS:
            scaler, model = fit(train, validation, method)
            x_test = scaler.transform([row[method] for row in test])
            # Column 1 gives the probability of the rotten label.
            scores = model.predict_proba(x_test)[:, 1]
            for row, score in zip(test, scores):
                row[method] = score

    results = [row for row in samples if row["split"] == "test"]
    for condition in ["original", "dimmed", "blurred"]:
        rows = [row for row in results if row["condition"] == condition]
        ellipse_count = sum(row["fallback"] for row in rows)
        print(condition, " | Ellipses used:", ellipse_count)
        summary(rows)

    # Report section 3.4 checks filenames without a known transformation prefix.
    subset = []
    for row in results:
        if row["condition"] == "original" and not row["named_transform"]:
            subset.append(row)

    print("No transformation prefix:", len(subset))
    truth = [row["target"] for row in subset]
    for method in METHODS:
        predictions = [row[method] >= 0.5 for row in subset]
        accuracy = balanced_accuracy_score(truth, predictions)
        print(f"{method:19}  BA {accuracy:.1%}")
    return results


def reference(polygons, shape):
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        points = np.array(polygon) * [(w - 1) / 100, (h - 1) / 100]
        cv.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def overlap(mask, reference_mask):
    intersection = (mask & reference_mask).sum()
    union = (mask | reference_mask).sum()
    return intersection / union


def check_masks(outlines):
    automatic, fixed, coverage, fruit_in_band = [], [], [], []
    for name, polygons in outlines.items():
        image = read_photo(name)
        lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)
        mask, _, _, _, _ = segment(lab)
        ref = reference(polygons, mask.shape)
        automatic.append(overlap(mask, ref))
        fixed.append(overlap(ellipse(mask.shape), ref))
        band = border(mask.shape, 0.12)
        coverage.append(band.mean())
        fruit_in_band.append(ref[band].mean())
    difference = np.array(automatic) - fixed
    print(f"Median IoU: automatic {np.median(automatic):.2f}, ellipse {np.median(fixed):.2f}")
    print("Masks below 0.50 IoU:", sum(value < 0.50 for value in automatic))
    print("Better, tied, worse:", sum(difference > 0), sum(difference == 0), sum(difference < 0))
    print(f"Median band size {np.median(coverage):.1%}, fruit in band {np.median(fruit_in_band):.1%}")


def panel(image, title):
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(320 / w, 225 / h)
    w, h = round(w * scale), round(h * scale)
    frame = np.full((265, 340, 3), 32, np.uint8)
    x, y = (340 - w) // 2, 33 + (225 - h) // 2
    frame[y:y+h, x:x+w] = cv.resize(image, (w, h), interpolation=cv.INTER_NEAREST)
    cv.putText(frame, title, (12, 23), cv.FONT_HERSHEY_SIMPLEX, 0.53, (245, 245, 245), 1, cv.LINE_AA)
    return frame


def preview(image, polygons, level, low, high, title="Original"):
    lab = cv.cvtColor(image, cv.COLOR_BGR2LAB)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask, fallback, raw, clean, used = segment(lab, level)
    ref = reference(polygons, mask.shape)
    edges, _ = texture(gray, low, high)
    patches, _ = dark_patches(gray, mask)

    marked = image.copy()
    marked[patches] = (0, 130, 255)
    for region, color in [(ref, (255, 170, 0)), (mask, (0, 255, 0))]:
        contours, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(marked, contours, -1, color, 2)
    band = border(gray.shape, 0.12)
    margin = image.copy()
    margin[~band] = 135
    kind = "Ellipse" if fallback else "Component"
    top = [
        panel(image, title),
        panel(raw * 255, f"Threshold {used}"),
        panel(clean * 255, "After morphology and filling")
    ]
    bottom = [
        panel(edges, f"Canny {low} / {high}"),
        panel(margin, f"Fruit in border: {ref[band].mean():.1%}"),
        panel(marked, f"{kind}   IoU {overlap(mask, ref):.2f}")
    ]
    return np.vstack([np.hstack(top), np.hstack(bottom)])


# OpenCV asks for a callback. We read the slider values in the loop below.
def nothing(value):
    pass


def viewer(outlines):
    window = "Fruit inspection"
    names = list(outlines)
    cv.namedWindow(window)
    cv.createTrackbar("Photo", window, 0, len(names) - 1, nothing)
    cv.createTrackbar("Mask (0 = auto)", window, 0, 255, nothing)
    cv.createTrackbar("Canny low", window, 40, 255, nothing)
    cv.createTrackbar("Canny high", window, 100, 255, nothing)

    last = None
    while True:
        index = cv.getTrackbarPos("Photo", window)
        level = cv.getTrackbarPos("Mask (0 = auto)", window)
        low = cv.getTrackbarPos("Canny low", window)
        high = cv.getTrackbarPos("Canny high", window)

        # Only redraw the preview when a slider moves.
        values = (index, level, low, high)
        if values != last:
            name = names[index]
            fruit = Path(name).parent.name.split("__")[0]
            title = f"{index}   {fruit} {Path(name).stem}"
            image = read_photo(name)
            if low > high:
                low, high = high, low
            frame = preview(image, outlines[name], level, low, high, title)
            cv.imshow(window, frame)
            last = values

        key = cv.waitKey(35) & 255
        if key in (27, ord("q")):
            break
        try:
            if cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) == 0:
                break
        except cv.error:  # The window may already be gone.
            break
        if key == ord("r"):
            cv.setTrackbarPos("Mask (0 = auto)", window, 0)
            cv.setTrackbarPos("Canny low", window, 40)
            cv.setTrackbarPos("Canny high", window, 100)
    cv.destroyAllWindows()


if __name__ == "__main__":
    cv.setNumThreads(1)
    outlines = json.loads((DATA / "fruit-outlines.json").read_text())
    if sys.argv[1:] == ["view"]:
        viewer(outlines)
    elif len(sys.argv) == 1:
        records = json.loads((ROOT / "results/split.json").read_text())["records"]
        check_masks(outlines)
        predictions = experiment(records)
        columns = ["local", "condition", "target", "fallback", "named_transform"] + METHODS
        with (ROOT / "fruit_predictions.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(predictions)
    else:
        print("Run python fruit.py or python fruit.py view")
