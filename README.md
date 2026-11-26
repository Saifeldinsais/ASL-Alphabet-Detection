# ASL Alphabet Detection with a Live Typing Interface

AMIT Data Science & AI Diploma graduation project (4 weeks, 1-2 members). The goal is to recognize American Sign Language letters from a webcam and write them as text in real time.

**Core idea: landmarks -> tabular data.** Instead of training a CNN on pixels, we use the MediaPipe Hand Landmarker to turn every image or webcam frame into 21 hand keypoints (x, y, z) = **63 numbers**. Classification then becomes a tabular problem, so the course's 8 preprocessing and evaluation steps apply naturally.

## Project structure

```
gp/
├── .venv/               Python 3.12 virtual environment (not committed)
├── requirements.txt     Python dependencies
├── check_env.py         Verifies libraries, MediaPipe model and webcam
├── data/
│   ├── raw/             Kaggle ASL Alphabet images (unzipped here)
│   └── processed/       CSVs: raw landmarks, cleaned/normalized features, own webcam samples
├── models/              hand_landmarker.task (MediaPipe) + trained classifier, label encoder, feature list
├── src/                 Reusable helpers: landmark extraction, feature normalization, shared by notebooks and app
├── notebooks/           01_eda_preprocessing.ipynb, 02_modeling_evaluation.ipynb
└── app/                 Live webcam application (OpenCV window)
```

## Setup

```bash
# Option A (uv)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Option B (plain venv)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Verify everything
.venv/bin/python check_env.py
```

- **macOS camera permission:** System Settings > Privacy & Security > Camera, enable it for the terminal app or IDE you run Python from (Terminal, iTerm, VS Code, ...). Restart that app afterwards.
- **Jupyter / VS Code kernel:** open a notebook, click "Select Kernel" > "Python Environments" and pick `.venv` (Python 3.12). To register it for classic Jupyter: `.venv/bin/python -m ipykernel install --user --name asl-gp`.
- **MediaPipe model missing?**
  ```bash
  curl -L -o models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  ```

## Dataset

Kaggle **ASL Alphabet** by grassknoted: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

- ~87,000 images, 200x200 px, **29 classes**: A-Z, `space`, `del`, `nothing`.
- Download and unzip into `data/raw/`.
- `space` and `del` become app gestures (space / backspace); `nothing` means no hand and is missing landmarks by design.
- Later, record about 200 of your own webcam samples per letter. They serve as a real-world test set (see Gotchas).

## Roadmap

### Week 1 - Data pipeline and first exploration
- [ ] Write a landmark extraction script (in `src/`): image -> 63 coordinate columns + `label`, `handedness`, `img_width`, `img_height`, `source`. Add a `--per-class N` option to subsample while developing.
- [ ] When no hand is detected, write a row of NaNs (keep the label). This is your genuine "missing values" step later.
- [ ] Run extraction on the full dataset (use multiprocessing, one detector per process) and save to `data/processed/`.
- [ ] Write a webcam data-collection script: press a key to choose the letter, save landmarks (same column format, `source="webcam"`) to a separate CSV.
- [ ] Step 1 - Explore: shape, dtypes, class counts, summary stats, detection rate per class.
- [ ] Step 2 - Duplicates: exact duplicates, and near-duplicates (video-burst frames: round coordinates or use a distance threshold) and decide what to drop.

### Week 2 - Cleaning and visualization
- [ ] Step 3 - Missing values: missingness is all-or-nothing per row (a hand is detected or not), so there is nothing sensible to impute. Justify **deletion** over imputation. `nothing` is missing by design, so treat it separately (e.g. keep it as a class by other means, or handle it in the app by "no hand detected").
- [ ] Feature normalization (wrist to origin, scale by hand size, mirror left hands) **before** outlier detection, otherwise "outliers" are just hands at different positions or distances.
- [ ] Step 4 - Outliers: try Z-score, IQR and Isolation Forest. Hint: fit **per class**, since letters differ naturally in shape. Compare how many rows each method flags and justify what you remove.
- [ ] Step 5 - Visualization, at least 5-7 plots: class balance, histograms/KDE of selected features, correlation heatmap, pairplot (a few features), average hand skeleton per letter, PCA (2D scatter colored by class), before/after normalization.

### Week 3 - Modeling and evaluation
- [ ] Step 6 - Imbalance: check class distribution after cleaning. Options: SMOTE, ADASYN, class weights. Apply resampling **only to the training split**, or inside CV via an `imblearn` Pipeline. Never before splitting.
- [ ] Baselines: DummyClassifier and Logistic Regression.
- [ ] Candidates: Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`), MLP. Tune with cross-validation.
- [ ] Step 7 - Over/underfitting: train vs CV score gap, learning curves, a validation curve, regularization. Try extra features such as fingertip-to-fingertip and fingertip-to-wrist distances, joint angles.
- [ ] Step 8 - Metrics: accuracy, macro precision/recall/F1, ROC-AUC (one-vs-rest), confusion matrix (which letters get confused, e.g. M/N/T), ROC curves, and a baseline vs final model table.
- [ ] Evaluate on your own webcam recordings as well, and compare with the random-split score.
- [ ] Save with joblib: the model, the **label encoder**, and the **feature column list**.

### Week 4 - Live app and delivery
- [ ] OpenCV window with live webcam feed; flip the frame for a selfie view (but keep the landmark handling consistent with training, see Gotchas).
- [ ] Smooth predictions over several frames (e.g. majority vote over the last N) and require the sign to be held for a moment before typing.
- [ ] Add a lock so holding a letter types it only once; the hand must change or leave before the same letter can repeat.
- [ ] Handle the `space` and `del` gestures; show the current text on screen.
- [ ] Optional: text-to-speech with the macOS `say` command.
- [ ] Write the report and prepare the slides (include the pipeline, the 8 steps, results, limitations).

## The 8 required steps for this dataset

| # | Step | What it means here |
|---|------|--------------------|
| 1 | Data exploration | Shape, dtypes, class counts, detection rate, coordinate ranges |
| 2 | Duplicates | Exact and near-duplicate rows from video-burst frames |
| 3 | Missing values | NaN rows where no hand was detected; delete (all-or-nothing), `nothing` class is by design |
| 4 | Outliers | Z-score / IQR / Isolation Forest on normalized features, per class |
| 5 | Visualization | Class balance, distributions, correlations, mean skeleton, PCA |
| 6 | Imbalance | SMOTE / ADASYN / class weights, training split only |
| 7 | Over/underfitting | Train vs CV gap, learning and validation curves, regularization, feature engineering |
| 8 | Metrics | Accuracy, macro P/R/F1, ROC-AUC OvR, confusion matrix, baseline vs final table |

## Gotchas (verified in this environment)

- **MediaPipe API changed.** MediaPipe 1.x removed `mp.solutions.hands`, which most online tutorials use. Use the Tasks API: `from mediapipe.tasks.python import vision, BaseOptions`, then `vision.HandLandmarker` with `vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"), num_hands=1, running_mode=vision.RunningMode.IMAGE)` (or `VIDEO` for the webcam). Wrap frames with `mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)` and call `detect(image)` for images or `detect_for_video(image, timestamp_ms)` for the webcam. OpenCV gives **BGR**, so convert to RGB first.
- **Coordinates are normalized per axis.** Landmark x and y are divided by image width and height separately. A 640x480 webcam frame and a 200x200 dataset image distort shapes differently, so multiply by the image size (rescale to pixels) before normalizing.
- **Normalize the hand itself.** Move the wrist to the origin and divide by a hand-size measure (e.g. wrist to middle-finger base). Mirror left hands so every sample looks like a right hand. MediaPipe's handedness label assumes a mirrored/selfie image, so mirroring all "Left" hands keeps dataset and webcam consistent. Use the exact same function in training and in the app.
- **Near-duplicate frames inflate accuracy.** Kaggle images come from video bursts, so a random train/test split puts almost identical frames on both sides and overestimates accuracy. Test on your own webcam recordings too (or split by groups) and discuss the gap in the report.
- **pandas 3 change.** `groupby(...).apply(...)` no longer passes the grouping column to the function. To sample N rows per class use `df.sample(frac=1, random_state=0).groupby("label").head(N)`.
- **XGBoost on macOS** needs `brew install libomp`. scikit-learn's `HistGradientBoostingClassifier` is an equivalent with no extra install.
- **Extraction speed.** Processing all 87k images in one process is slow. Use multiprocessing (one detector per process), and subsample per class while developing.

## Getting help

At any step you can ask Claude Code for hints, explanations, or a review of your work. It is set up to guide you, while you write the solution yourself.
