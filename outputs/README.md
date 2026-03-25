# 📦 Outputs Directory

This directory stores trained model artifacts and evaluation outputs.

**Files are not tracked by git** (binary artifacts are too large).

## Expected Files

| File | Source | Description |
|------|--------|-------------|
| `best_model.pkl` | Notebook 03 | Trained model pipeline (joblib) |
| `predictions_test.csv` | Notebook 03 | Test set predictions with probabilities |
| `figures/` | Notebooks 01-03 | ROC curves, PR curves, slice plots |
| `pipeline.log` | Runtime | Application log file |

## How to Generate

Run Notebook 03 (`03_Model_Development.ipynb`) to produce the model and predictions.
