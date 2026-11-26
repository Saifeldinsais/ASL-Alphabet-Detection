# ASL Alphabet Detection with a Live Typing Interface

AMIT Data Science & AI Diploma graduation project. The system recognizes American Sign Language letters from images or a webcam and writes them as text.

**Idea:** instead of training a CNN on pixels, the MediaPipe Hand Landmarker turns every image into 21 hand points (x, y, z) = 63 numbers. Classification then becomes a tabular problem: `image -> MediaPipe landmarks -> normalize -> classifier -> letter`.

Repository: https://github.com/Saifeldinsais/ASL-Alphabet-Detection

## Project structure

```
gp/
├── notebooks/
│   └── asl_project_demo.ipynb   The whole project: data, analysis, training, testing, webcam interface
├── models/
│   ├── hand_landmarker.task     MediaPipe hand model (committed)
│   └── asl_model.joblib         Trained model, created by the notebook (not committed)
├── data/
│   ├── raw/                     Downloaded datasets (not committed)
│   └── processed/               landmarks.csv cache, created by the notebook (not committed)
├── src/make_split.py            Standalone helper, not used by the notebook
├── requirements.txt             Python dependencies
└── check_env.py                 Checks libraries, MediaPipe model and webcam
```

## Setup

All commands are run from inside the `gp/` folder. Python 3.12 is required.

```bash
cd gp

# Option A: uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Option B: plain venv
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Check the environment
.venv/bin/python check_env.py
```

If `models/hand_landmarker.task` is missing:

```bash
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Data

The datasets are not in the repository. Download both from Kaggle and unzip them into `gp/data/raw/`.

| Use | Dataset | Content |
|-----|---------|---------|
| Train / validation | [grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | 29 classes (A-Z, `space`, `del`, `nothing`) x 3000 images |
| Test | [danrasband/asl-alphabet-test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test) | 30 images per class, different signers |

The notebook expects exactly this layout:

```
gp/data/raw/grassknoted/asl_alphabet_train/asl_alphabet_train/A/A1.jpg ...
gp/data/raw/danrasband/A/A0001_test.jpg ...
```

Each class has its own folder (`A`, `B`, ..., `space`, `del`, `nothing`). If your unzip adds an extra folder level, move the folders so the paths match.

## Run

1. Open the notebook with Jupyter:
   ```bash
   .venv/bin/jupyter notebook notebooks/asl_project_demo.ipynb
   ```
   or open it in VS Code and select the `.venv` (Python 3.12) kernel.
2. Run All.

The first run extracts landmarks from about 88k images (about 11 minutes) and caches them in `data/processed/landmarks.csv`. Later runs reuse the cache and take about 30 seconds. The trained model is saved to `models/asl_model.joblib`.

### Webcam interface (section 7)

Run the last cell of the notebook (after the model has been saved). A window opens with the live camera, the current prediction and the written text.

- Hold a sign for about 15 frames to write the letter.
- The `space` sign adds a space, the `del` sign deletes the last character.
- Press `q` to quit and `c` to clear the text.
- Use your right hand and a plain background.
- macOS: allow camera access in System Settings > Privacy & Security > Camera for Terminal or VS Code, then restart that app.

## Notebook sections

| Section | Content | Required step |
|---------|---------|---------------|
| 1 | Imports and paths | |
| 2 | Load data: frame-based 85/15 train/validation split per class (avoids near-duplicate leakage), landmark extraction | |
| 3 | Data analysis and visualization (7 plots) | Exploration, visualization |
| 4 | Preprocessing: duplicates, missing values (images with no detected hand are dropped, so the `nothing` class is removed, leaving 28 classes), normalization, outliers (Z-score, IQR, Isolation Forest), SMOTE, scaling | Duplicates, missing values, outliers, imbalance |
| 5 | Training: Logistic Regression, KNN, Random Forest, MLP; overfitting check, learning curve | Over/underfitting |
| 6 | Testing: metrics, confusion matrix, classification report, save model | Metrics |
| 7 | Webcam interface | |

## Results

| Model | Val accuracy | Test accuracy | Test macro F1 |
|-------|--------------|---------------|---------------|
| Logistic Regression (baseline) | 0.929 | 0.872 | 0.861 |
| MLP (best) | 0.950 | 0.891 | 0.883 |

The test set comes from different signers, so it is lower than validation. The weakest letters are N, C, M and O; V is often predicted as K.

## Notes

- MediaPipe 1.x removed `mp.solutions.hands`. The project uses the Tasks API (`vision.HandLandmarker`).
- XGBoost is not used because it needs `brew install libomp` on macOS.
