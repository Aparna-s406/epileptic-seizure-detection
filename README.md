# Detecting Epileptic Seizures from EEG Data

Predicting whether a one-second brain-wave (EEG) recording contains an **epileptic seizure**, using machine learning — and evaluating it the way a clinical model actually should be judged.

This project demonstrates the complete machine learning workflow for a healthcare classification problem, from preprocessing raw EEG data to developing, evaluating, and interpreting predictive models. The notebook is written so that readers without a technical background can understand both the problem and the reasoning behind each step.
## The problem

A seizure is a sudden burst of abnormal electrical activity in the brain. An EEG records that activity as a wiggly line, stored as numbers. Each row of the data is one second of a person's brain activity — 178 measurements — and the task is to decide: seizure, or not?

## The data

The public [Epileptic Seizure Recognition](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition) dataset: 11,500 one-second EEG recordings, 178 measurements each. The label originally has five categories; only category 1 is a seizure, so I simplify it to a yes/no. About 1 in 5 rows is a seizure, so the data is **imbalanced** — which shapes how I measure success. In this project, the original EEG signal samples are used directly as input features without additional signal-processing or handcrafted feature extraction.

## What I did

1. **Cleaned and explored** the data (dropped a non-feature ID column, checked for missing values, looked at the class balance).
2. **Split off a sealed 20% test set** that I don't touch until the very end.
3. **Compared three models fairly** using cross-validation on the *training* data only:
   - Logistic Regression (simple baseline)
   - Random Forest
   - Gradient Boosting
4. **Selected the best-performing model based on cross-validated recall.** (best cross-validated recall), then evaluated *only that model* on the sealed test set — so the final number is honest.
5. **Judged it on clinical metrics** — sensitivity and specificity and AUC, not plain accuracy (which is misleading on imbalanced data).
6. **Explained the model** with permutation importance (which measurements mattered most).
7. **Showed how a new patient's recording** flows through and gets a prediction, with no answer needed.

## Why not accuracy?

With ~80% of rows being non-seizures, a lazy model that always guesses "no seizure" would be ~80% accurate while catching zero seizures. Useless. So I lead with **sensitivity** (of all real seizures, how many were caught — the costly error to miss) alongside **specificity** (avoiding false alarms).

## Results

_Fill in with your own numbers after running:_

| Model | Cross-val recall (train) |
|---|---|
| Logistic Regression | 0.434 |
| Random Forest | 0.882 |
| Gradient Boosting | 0.868 |

Winner on the sealed test set: **_model_: Random forest** — sensitivity 0.90, specificity 0.992, AUC 0.997

## How to run

No installation needed — open the notebook in **Google Colab** or **Kaggle**:

1. Open `Seizure_Detection_Project.ipynb`.
2. Add the dataset CSV (`Epileptic Seizure Recognition.csv`).
3. Run the cells top to bottom.

## What I learned, and limitations

This project taught me the habits that matter for clinical ML: honest test-set discipline, fair model comparison, clinical-appropriate metrics, and explainability. It's a clean dataset, though, and real clinical data is messier. The next refinement I'd make is **patient-level splitting** (never letting one person's recordings appear in both train and test). The bigger real-world problem — the kind the Australian Epilepsy Project tackles — goes much further: combining MRI, genetics, and cognition, and generalising across hospitals and scanners.

## Tech

Python · pandas · NumPy · scikit-learn · matplotlib

---
*Aparna Chakkalakal Sudhir*
