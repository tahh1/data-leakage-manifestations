# Replication Package

## Understanding How Data Leakage Manifests in Real-World Machine Learning Notebooks

This repository contains the replication materials for the IST special issue under review paper:

**Taha Draoui et al.**\
_Understanding How Data Leakage Manifests in Real-World Machine Learning
Notebooks_\
Preprint submitted to Elsevier, February 17, 2026.

---

# Repository Structure

    .
    ├── Data
    │   ├── files/
    │   ├── Dataset annotation.csv
    │   ├── dataset.bin
    │   └── dataset.bin.meta.json
    │
    └── scripts
        ├── extract_call.py
        ├── collapse_and_rank_apis.py
        └── train_model.ipynb

---

# 1. Dataset Overview

## 1.1 Manually Annotated Dataset

**File:**\
Data/Dataset annotation.csv

Each row corresponds to a Train--Test Instance (model pair) and
includes:

- Preprocessing leakage label (binary)
- Overlap leakage label (binary)
- Extracted leakage-sensitive API calls
- Identified leakage transformation patterns

---

## 1.2 Raw Notebooks and Generated Slices

**Directory:**\
Data/files/

This folder contains:

- Original notebook-derived source files
- Generated model-pair slices used for fine-grained leakage analysis

The slicer implementation is available in a separate repository [here](https://github.com/tahh1/ml-slicer).

---

## 1.3 Graph Dataset for GNN Training

**Files:** - Data/dataset.bin - Data/dataset.bin.meta.json

These files contain preconstructed data dependency graphs used to train
the GNN-based leakage detector.

⚠️ The full implementation of the graph construction infrastructure is available here [here](https://github.com/tahh1/leakcheck-GNN/tree/main)

---

# 2. Reproducing the Empirical Analysis

## Extract Leakage-Sensitive API Calls

```bash
cd scripts
python extract_call.py
```

Actual leakage counts are done manually.

---

# 3. Reproducing the GNN-Based Leakage Detection

## Requirements

- PyTorch (for training the GNN model)

- DGL (Deep Graph Library) (for graph loading and message passing)

- NumPy

- Pandas

- scikit-learn (for evaluation metrics)

- tqdm

- Jupyter Notebook

## Train the Model

Open:

scripts/train_model.ipynb

This notebook:

1.  Loads dataset.bin and metadata
2.  Loads the test data of Draoui et al.
3.  Trains a GGNN
4.  Reports precision, recall, and F1-score for preprocessing and
    overlap leakage and fine-grained performance
