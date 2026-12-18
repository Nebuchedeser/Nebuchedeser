# Bottle label inspection

This OpenCV pipeline locates the bottle neck, then checks the position and rotation of two labels. It compares template matching on the printed artwork with rectangle detection using Canny edges.

**Template matching flagged all 54 bottles with target faults.** It identified the exact fault set on 46 and raised 12 false alarms on 94 normal bottles. Eleven false alarms involved the lower text label. Canny edges caught more misplaced labels (6 of 9 versus 3 of 9), so the preferred method depends on which errors matter most.

[Results](#reading-the-results) · [Per-bottle predictions](results/test_predictions.csv) · [Detector](bottle.py)

## Setup

1. From this directory, place the [MVTec LOCO AD juice bottle category](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) in `data/juice_bottle/`. It should contain `train/`, `validation/`, `test/`, `ground_truth/` and `defects_config.json`. The images and masks are excluded from Git. You can inspect the saved predictions and run `python results/intervals.py` without downloading the dataset.
2. Use Python 3.12. On macOS or Linux, run these commands to set up the environment.

       python3.12 -m venv .venv
       source .venv/bin/activate
       python -m pip install -r requirements.txt

   On Windows PowerShell, use these commands.

       py -3.12 -m venv .venv
       .\.venv\Scripts\python.exe -m pip install -r requirements.txt

   For the commands below, Windows users can replace `python` with `.\.venv\Scripts\python.exe`. On Mac or Linux, repeat the activation command each time you open a new terminal.

3. Choose the viewer, the full evaluation or the optional comparison. After setup all three run offline. The viewer needs a desktop with a display and the regular OpenCV package in the requirements file.

### See one example

    python bottle.py view

A window opens with six views of one photograph. The first three show the original bottle, the neck and search areas, and the Canny edges. The last three show decisions from template matching, rectangles fitted to Canny edges, and rectangles fitted after closing small gaps. The table below the pictures has two rows per method. Each row gives the score and its minimum, the expected and measured center row, the vertical shift and limit in pixels, and the decision. Positive means down. A dash indicates a missing measurement or a position skipped after a weak score. The verdict also considers horizontal movement and rotation.

- Move **Photo** between 0 and 329. Start with **145** for a shifted label, **9** for a false alarm on the lower label, **321** for a quarter turn and **3** for a false alarm after closing.
- On the second panel, the red cross marks the neck. Cyan and yellow mark the two search areas. In the last three panels, cyan marks the expected label position, green marks an accepted match and red marks a placement or angle warning. A missing verdict leaves only the expected outline.
- Change **Canny low** and **Canny high** to see how the edges and rectangles change. Keep low below high for a simple demonstration.  
- **Template %** starts at 0, which uses the original minimum for each label (about 0.693 on top and 0.646 below). A value from 1 to 100 sets one minimum for both labels. Try 40 on Photo 145. The top score of 0.433 now passes 0.40, so the template verdict changes from missing to misplaced plus rotated. Only the displacement is real.
- Press **h** to see a histogram of the neck crop and the fixed and Otsu masks before closing. The cyan line marks 36. Orange marks Otsu’s threshold and covers cyan if the two coincide. Bar heights use square roots to make small counts visible. Press **h** again to return.
- Press **r** to restore Canny 22 and 65, the original template minimums and the six panels. The photo stays selected. Press **q** or **Esc** to close.
- The viewer uses the saved validation limits. Changing sliders only changes the preview.

### Compare the two neck thresholds

    python thresholds.py

This optional run reads the reference CSV and calibration, computes the automatic threshold on each blurred neck crop and writes or replaces `neck_comparison.csv` beside the script. Compare it with `results/neck_comparison.csv`. The two masks are compared before closing. The neck coordinates come from the same row search after closing. The candidates and label limits stay fixed. Columns starting with `fixed_` give the original values. The unprefixed method columns give the Otsu predictions.

| Fixed 36 → Otsu | Templates | Canny | Canny with closing |
|---|---:|---:|---:|
| Targets flagged out of 54 | 54 → 54 | 48 → 48 | 48 → 48 |
| Exact fault sets out of 54 | 46 → 46 | 42 → 42 | 37 → 37 |
| False alarms out of 94 | 12 → 13 | 14 → 15 | 39 → 41 |
| Changed bottle verdicts out of 330 | 9 | 9 | 10 |

The comparison uses the limits from the original calibration. The full evaluation uses a fixed threshold of 36. The separate comparison leaves the reference files intact.

### Evaluate all 330 test images

    python bottle.py

The script takes four reference crops from three training photos, sets limits from 54 normal validation bottles and processes all 330 test photos. It prints counts, percentages and the number of lower-label false alarms and writes `bottle_predictions.csv` beside the script. It replaces that file on each run. The reference files in `results/` stay intact.

Open `bottle_predictions.csv` alongside `results/test_predictions.csv`. The two files should agree row by row with the supplied data and package versions. The first row after the header corresponds to Photo 0. Each row gives the source ID, the dataset annotations, the target types and the predictions. A blank prediction means the method found no target fault. A vertical bar separates multiple fault names. Columns ending in `_top` and `_bottom` refer to the two labels.

The other saved files document the experiment. `calibration.json` contains the six sets of limits and the crop coordinates. `metrics.json` gives the summary figures. The short script regenerates the predictions CSV and prints the summary.

For the optional 95% Wilson intervals, run the following command. It uses the original counts in `results/metrics.json` and does not change any experiment files.

    python results/intervals.py

## Reading the results

| Test outcome | Templates | Canny | Canny with closing |
|---|---:|---:|---:|
| Missing type identified | 36/36 | 36/36 | 36/36 |
| Misplaced type identified | 3/9 | 6/9 | 2/9 |
| Rotated type identified | 9/9 | 2/9 | 0/9 |
| Target bottles flagged for any reason | 54/54 | 48/54 | 48/54 |
| Exact set of fault names | 46/54 | 42/54 | 37/54 |
| Normal bottles flagged | 12/94 | 14/94 | 39/94 |
| Other anomalous bottles flagged | 58/182 | 44/182 | 101/182 |

Of the 12 normal bottles flagged by templates, 11 triggered a warning on the lower text label. Canny flagged 14 normal bottles and 13 of those warnings involved the lower label. See Photo 9 in the viewer.

A correct fault name can appear alongside a wrong warning. Exact agreement requires all and only the annotated target types at bottle level. Only normal bottles enter the false alarm rate. The 182 other anomalies include issues such as incorrect fill level. There are only nine misplaced and nine rotated cases, all photographed in one setting.

## Code map

Keep the four Python files together. Start with `bottle.py` for the full evaluation or viewer.

1. **bottle.py** processes one photograph. Read `detect` first. It finds the neck and checks both labels with the three settings. Follow `template_match` to see the artwork search, or `find_rectangle` to see how Canny edges become boxes. Then read `classify` to see how the program names a fault.
2. **study.py** runs the experiment. It calibrates the limits on the validation photographs, checks predictions against the masks, writes the CSV and prints a summary. It calls the same functions in `bottle.py` for every image.
3. **viewer.py** displays the measurements and handles the sliders. It uses the same detector with saved limits. It leaves the experiment files alone.
4. **thresholds.py** provides the mask images for the viewer. Run it separately to compare the neck thresholds on all test photos.

`results/intervals.py` computes 95% Wilson intervals from the saved counts.

## Dataset and credit

The pipeline used 335 training images as a reference pool, 54 validation images and 330 test images in one fixed camera setup. The [pinned mirror](https://huggingface.co/datasets/Rafa612/mvtec_loco/tree/839fee8178c10d2e50afddc671238ba85d9975d9/juice_bottle) provides the test data.

Photographs and masks © 2022 MVTec Software GmbH. The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep `data/juice_bottle/readme.txt` and `license.txt` with the images.

Paul Bergmann, Kilian Batzner, Michael Fauser, David Sattlegger and Carsten Steger (2022). [Beyond Dents and Scratches. Logical Constraints in Unsupervised Anomaly Detection and Localization](https://doi.org/10.1007/s11263-022-01578-9). International Journal of Computer Vision.

*Developed as part of the MSc Data Science course ITC6109 Machine Vision at Deree, The American College of Greece, December 2026.*
