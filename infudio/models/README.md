# Infudio Model Weights Directory

This directory stores trained machine learning models used by `infudio` for acoustic event classification and forensic analysis.

## Supported Models

### 1. Sound Classifier (`sound_classifier.joblib` or `sound_classifier.onnx`)
* **Task**: Multi-class physical and environmental sound identification (50 classes, ESC-50 benchmark).
* **Architecture**: `ExtraTreesClassifier` or `HistGradientBoostingClassifier` trained on 59-dimensional dense acoustic feature vectors.
* **Input Features**:
  * 10 envelope/temporal metrics (centroid, attack/decay ms, crest factor, ZCR, band energy ratios)
  * 26 MFCC metrics (13 means + 13 stds)
  * 16 8-band power metrics (8 means + 8 stds)
  * 7 spectral contrast metrics
* **Fallback**: If `sound_classifier.joblib` is not present, `infudio` automatically and gracefully falls back to deterministic rule-based acoustic heuristics.

## Training Your Own Model

A turnkey, 1-click training notebook is provided in [`notebooks/train_sound_classifier_kaggle.ipynb`](../../notebooks/train_sound_classifier_kaggle.ipynb):
1. Open the notebook in Kaggle (free CPU/GPU).
2. Run all cells to download ESC-50, apply audio degradation & codec augmentations, and train the model.
3. Download `sound_classifier.joblib` and `model_metadata.json` from the Kaggle output.
4. Drop them into this directory (`infudio/models/`).
