<div align="center">

# 💳 Credit Card Fraud Detection

**Finding 473 frauds among 283,726 card transactions.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

<img src="images/precision_recall.png" alt="Precision and recall curves: Random Forest scores 0.84 PR-AUC, ahead of both Logistic Regression models at about 0.75" width="650">

</div>

## Overview

Only 0.17% of the transactions in this dataset are fraud. A model that always answers "normal" is 99.8% accurate and catches nothing, so this project measures what matters instead: how many frauds are caught, and how many alerts are false.

## Results

The final Random Forest was tested once, on 56,746 transactions it had never seen:

| | Test set |
| --- | :---: |
| **Frauds caught (recall)** | **71 of 95 (74.7%)** |
| **Alerts that were really fraud (precision)** | **71 of 74 (95.9%)** |
| False alarms | 3 |
| PR-AUC | 0.796 |

| Predictions | What the model relies on |
| :---: | :---: |
| <img src="images/confusion_matrix.png" alt="Confusion matrix: 71 frauds caught, 24 missed, 3 false alarms"> | <img src="images/feature_importance.png" alt="V17, V12 and V14 are the most important features"> |

### Model comparison

Scores from 5-fold cross-validation on the training data:

| Model | PR-AUC | Precision | Recall |
| --- | :---: | :---: | :---: |
| **Random Forest** | **0.840** | 91.6% | 80.7% |
| Logistic Regression | 0.752 | 77.0% | 77.8% |
| Logistic Regression (balanced) | 0.739 | 84.9% | 77.5% |

Precision and recall are measured at each model's best F1 threshold.

## Key decisions

- **Duplicates removed before splitting.** The file has 1,081 repeated rows. Left in, the same transaction could appear in both training and test data.
- **PR-AUC instead of accuracy,** because the classes are so unbalanced.
- **Threshold chosen on the training data.** The default 0.5 is arbitrary, so the cut-off (0.404) was picked with cross-validation to maximise F1.
- **`Time` left out.** It counts seconds since the first row of the file and means nothing for a new transaction.

## Run it yourself

You need Python 3.11 or later.

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it in the `data/` folder. At 150 MB it is too large for GitHub.
2. Install the requirements:

   ```bash
   python -m venv .venv

   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux

   pip install -r requirements.txt
   ```

3. Train the models, then score your own transactions:

   ```bash
   python train.py                      # takes several minutes
   python predict.py transactions.csv   # writes predictions.csv
   ```

## Project structure

```text
├── train.py             Compares the models and saves the best one
├── predict.py           Scores new transactions
├── exploration.ipynb    Data exploration
├── fraud/
│   ├── data.py          Loading, cleaning and splitting
│   ├── models.py        The models compared
│   ├── evaluation.py    Metrics and threshold choice
│   └── plots.py         Charts
├── results.json         All scores from the last run
└── images/              Charts used in this page
```

## Limitations

- The test set has only 95 frauds, so the results can shift by a few points with a different split.
- The data covers two days in September 2013. Fraud patterns change, so a live system would need regular retraining.
- `V1` to `V28` are anonymised, so individual predictions are hard to explain.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), Machine Learning Group, Université Libre de Bruxelles.
