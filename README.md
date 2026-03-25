# 🎬 Netflix Data Labeling Lab — MLOps Pipeline

> **End-to-End Weak Supervision, Data Augmentation, and Model Development Pipeline**

**Author:** Anshuman Singh (`singh.anshuma@northeastern.edu`)  
**Course:** MLOps Lab — Northeastern University

---

## 🧠 Overview

This project demonstrates a production-grade **data labeling and ML pipeline** using the **Netflix Titles dataset**. The goal is to automatically classify Netflix content as **family-friendly** or **not family-friendly** using:

- **Weak Supervision** — Rule-based labeling functions (no manual annotation)
- **Data Augmentation** — NLP-based text augmentation for class balancing
- **Model Development** — Multi-model comparison with slice-based evaluation
- **MLOps Best Practices** — Config management, data validation, CI/CD, structured testing

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Netflix MLOps Pipeline                         │
├──────────────────┬──────────────────┬────────────────────────────────┤
│   📥 Notebook 1  │   🔄 Notebook 2  │   🤖 Notebook 3               │
│   Data Labeling  │   Augmentation   │   Model Development           │
│                  │                  │                                │
│  • Load raw CSV  │  • Class balance │  • Feature engineering         │
│  • Clean & prep  │  • Synonym swap  │  • TF-IDF + numeric + cat     │
│  • Define LFs    │  • Random delete │  • LogReg / RF / LinearSVC    │
│  • Majority vote │  • Merge & save  │  • 5-fold CV + slicing        │
│  • Validate data │                  │  • SHAP explainability         │
└──────────────────┴──────────────────┴────────────────────────────────┘
         │                  │                      │
         ▼                  ▼                      ▼
   labeled_family.csv  augmented.csv     best_model.pkl + predictions
```

---

## 🗂️ Project Structure

```
netflix-mlops-data-labeling-lab/
├── notebooks/
│   ├── 01_Data_Labeling.ipynb         # Weak supervision & labeling
│   ├── 02_Data_Augmentation.ipynb     # NLP augmentation & balancing
│   └── 03_Model_Development.ipynb     # Training, slicing, evaluation
├── src/
│   ├── __init__.py
│   ├── utils.py                       # Shared helper functions
│   ├── config.py                      # YAML configuration loader
│   └── data_validator.py              # Data quality validation
├── tests/
│   ├── test_utils.py                  # Unit tests for utilities
│   └── test_data_validator.py         # Unit tests for validation
├── data/                              # CSV datasets (gitignored)
├── outputs/                           # Model artifacts (gitignored)
├── .github/workflows/ci.yml           # CI pipeline (pytest + lint)
├── config.yaml                        # Centralised configuration
├── Makefile                           # Common project commands
├── requirements.txt                   # Pinned dependencies
└── README.md                          # This file
```

---

## ⚙️ Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/anshuman-dataverse/mlops-lab1.git
cd mlops-lab1
```

### 2. Set Up Environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install
```

### 3. Add Data
Download `netflix_titles.csv` from [Kaggle](https://www.kaggle.com/shivamb/netflix-shows) and place it in `data/`.

### 4. Run the Notebooks
```bash
jupyter notebook notebooks/
```
Execute in order: `01 → 02 → 03`

### 5. Run Tests
```bash
make test
```

---

## 🧪 MLOps Features

| Feature | Implementation |
|---------|---------------|
| **Configuration Management** | `config.yaml` — centralised paths, hyperparameters, labeling rules |
| **Data Validation** | `src/data_validator.py` — schema checks, null detection, label balance |
| **Structured Logging** | Python `logging` module throughout `src/` modules |
| **Unit Testing** | `pytest` suite in `tests/` covering utils and validation |
| **CI/CD Pipeline** | GitHub Actions runs tests on every push to `main` |
| **Reproducibility** | Pinned dependencies, fixed random seeds, relative paths |
| **Model Explainability** | SHAP feature importance in Notebook 3 |

---

## 📈 Results Summary

| Metric | Score |
|--------|-------|
| **ROC-AUC (5-Fold CV)** | 0.99 |
| **Test ROC-AUC** | 0.999 |
| **Precision / Recall (Family)** | 0.94 / 0.92 |
| **Slice Avg Accuracy** | > 0.93 |

✅ Near-perfect classification demonstrating successful weak-label learning and generalization across data slices.

---

## 🧮 Tech Stack

| Category | Libraries |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Data** | pandas, numpy, scipy |
| **ML** | scikit-learn (LogReg, RF, SVC), joblib |
| **NLP** | nltk (WordNet), TF-IDF |
| **Visualization** | matplotlib, seaborn |
| **Explainability** | SHAP |
| **Config** | PyYAML |
| **Testing** | pytest |
| **CI/CD** | GitHub Actions |

---

## 🧠 Key Learnings

- **Weak Supervision** enables high-quality label generation without costly manual annotation
- **Lightweight Augmentation** effectively balances small, skewed datasets
- **Slice-Based Evaluation** is critical for model fairness and reliability
- **Data Validation** catches quality issues before they corrupt model training
- Combining **TF-IDF text features** with interpretable models yields reliable, explainable results

---

## 📄 License

This project is for academic purposes at Northeastern University.
