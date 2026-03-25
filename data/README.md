# 📂 Data Directory

This directory stores all CSV datasets used by the Netflix Data Labeling Lab.

**Files are not tracked by git** (they are too large for version control).

## Expected Files

| File | Source | Description |
|------|--------|-------------|
| `netflix_titles.csv` | [Kaggle](https://www.kaggle.com/shivamb/netflix-shows) | Raw Netflix catalogue |
| `netflix_labeled_family.csv` | Notebook 01 output | Weakly labeled dataset |
| `netflix_augmented.csv` | Notebook 02 output | Augmented & balanced dataset |
| `netflix_family_labels_min.csv` | Notebook 01 output | Compact labeled subset |

## How to Obtain

1. Download `netflix_titles.csv` from Kaggle and place it here.
2. Run the notebooks in order to generate the remaining files.
