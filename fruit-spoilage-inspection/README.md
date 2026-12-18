# Fruit spoilage classification

Separate logistic regression models classify apples and oranges as healthy or rotten. The models trained on whole images correctly classified **147 of 176 test photos**. Models using only the outer border got 145 right. To investigate what the models could see, we compared four feature sets on the same images under three conditions.

| Input | Original | Dimmed | Blurred |
|---|---:|---:|---:|
| Whole image | 147 (83.5%) | 139 | 148 |
| Fruit only | 134 (76.1%) | 139 | 132 |
| Fruit and dark patches | 140 (79.5%) | 141 | 135 |
| Border only | 145 (82.4%) | 142 | 141 |

Each column counts correct classifications of the same 176 photos. The [border review](results/border-review.csv) found visible fruit in 20 of 24 validation crops. The border model could therefore use fruit pixels as well as background cues. Testing on new camera setups would help separate those effects.

[Predictions](results/predictions.csv) · [Metrics](results/metrics.json) · [Source code](fruit.py)

## Setup

Use Python 3.12. Run these commands from this folder.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

On Windows use py -3.12 -m venv .venv and activate with .venv\Scripts\Activate.ps1. Use desktop OpenCV for the trackbars.

## Data

Muhammad Subhan, Fruit and Vegetable Disease (Healthy vs Rotten), version 1.
https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten

The photos are excluded from Git. [The sample manifest](results/split.json) lists all 880 files with their groups, split and checksums. If data/images is missing, restore the photos using one of these commands.

    python get_data.py --archive "/path/to/the/full/Kaggle/archive.zip"
    python get_data.py

The second option requests the images one at a time over the internet. Rerun it after an interruption to verify the existing files and resume. Use the original Kaggle archive if individual downloads are unavailable. With all photos present, python get_data.py checks the files against their saved SHA-256 checksums without downloading them.

## Run the evaluation

    python fruit.py

The script checks the masks, fits separate apple and orange models and evaluates each test photo as supplied, dimmed and blurred. It writes fruit_predictions.csv and leaves results/ unchanged. The four score columns give the predicted probability for the rotten label. A score of at least 0.50 counts as rotten. Target 0 means healthy and 1 means rotten.

We grouped related photos once during data preparation. The experiment reads those group assignments from results/split.json. It contains 528 training, 176 validation and 176 test photos. Reusing the split makes comparisons consistent. The supplied predictions.csv contains the original per-image measurements. Metrics and the visual checks are in results/.

## Classification pipeline

1. `read_photo` opens a photo with `cv.imread` and resizes it. If OpenCV cannot open a photo, the script stops and names the file.
2. `segment` compares the pixels with colors near the margins. Otsu chooses the threshold. Opening removes small specks and closing joins nearby regions. If no component passes the size and position checks, the program uses a central ellipse.
3. `features` chooses the pixels to measure. `describe_region` calculates 50 numbers for each region. The fruit and patches method adds four values from `dark_patches`.
4. `fit` trains logistic regression models. Validation photos help select the setting for each model. `experiment` then scores the test photos.
5. `check_masks` compares outlines. `summary` checks the labels. The additional function `confidence_intervals` repeats the comparison on resampled test photos to estimate how much the differences can vary.

## OpenCV viewer

    python fruit.py view

This command opens a window that shows how the program finds the fruit. Use the Photo slider to examine 24 validation images. Set Mask to zero for the automatic threshold. Canny low and high change the edge map independently. Press r to reset the settings and q or Esc to close. The preview does not change the experiment.

Blue shows the approximate AI-traced reference, green the selected region and orange the locally dark patches. The outlines were not independently reviewed by a person. Orange marks do not identify confirmed damage.

Try Photo 8 for a close fit, 11 for the fallback ellipse and 23 for the apple on a tray. Changing the Canny sliders affects the edge view only. Changing Mask affects the selected region. The saved results stay the same.

*Developed as part of the MSc Data Science course ITC6109 Machine Vision at Deree, The American College of Greece, December 2026.*
