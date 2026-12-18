<div align="center">

# HARSM - Smartphone Activity Recognition: Shuffled Windows vs People the Model Has Never Seen
### 10,299 Windows from 30 Volunteers, 561 Features, Logistic Regression vs LightGBM, Per-Subject Accuracy and an Enrolment Test

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20240%20HAR-111827?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-0F766E?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**A phone on the waist records 2.56-second windows of movement, and a model names the activity. Shuffled cross-validation reports 99.2 %. On people the model has never seen, it is 95.4 %: the error rate is six times higher, and one user in nine gets 86 %.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>99.2 → 95.4 %</h2><sub>LightGBM accuracy, shuffled windows vs whole subjects held out</sub></td>
<td align="center"><h2>95.8 %</h2><sub>logistic regression on unseen subjects: the simpler model wins</sub></td>
<td align="center"><h2>86.4 %</h2><sub>accuracy for the worst of the 9 official test subjects</sub></td>
<td align="center"><h2>55 %</h2><sub>of errors on new users are sitting vs standing</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Design](#problem--design)
2. [Data Audit](#data-audit)
3. [Results](#results)
4. [Visual Evidence](#visual-evidence)
5. [Limits](#limits)
6. [Quickstart & Reproduction](#quickstart--reproduction)
7. [Project Structure](#project-structure)
8. [Conclusion](#conclusion)
9. [Author](#author)

---

## Problem & Design

An activity tracker is trained on a panel of volunteers and then used by everyone else. The score that matters is accuracy on a person who was not in the training set.

- **Data:** UCI "Human Activity Recognition Using Smartphones" (id 240): 30 volunteers, 6 activities, 2.56 s windows with 50 % overlap, 561 features from the accelerometer and gyroscope.
- **Three schemes:** shuffled 5-fold over windows; 5-fold grouped by subject; the official split (21 training subjects, 9 test subjects).
- **Two models:** multinomial logistic regression on standardised features, LightGBM (200 trees, 30 % of features per tree).
- **Enrolment test:** for each official test subject, the first *k* labelled windows of each activity (k = 0 to 20, up to 27 s) join the training set; accuracy is measured on that subject's other windows.

---

## Data Audit

| Check | Value |
|---|---:|
| Windows | 10,299 |
| Subjects | 30 (21 train, 9 test) |
| Windows per subject | 281 to 409 |
| Feature names repeated in `features.txt` | 84 (renamed `name#2`, `name#3`) |
| Duplicate windows | 0 |

- **Consecutive windows overlap by half.** A shuffled split puts a window's neighbour, which shares 1.28 s of the same signal, in the training set.
- The 84 repeated names (the `bandsEnergy` blocks of the three axes) would silently collapse into one column in a dictionary or a strict data frame: they are made unique before modelling.

---

## Results

| Scheme | Logistic regression | LightGBM |
|---|---:|---:|
| Shuffled windows (5-fold) | 98.46 % | **99.23 %** |
| Grouped by subject (5-fold) | **95.81 %** | 95.37 % |
| Official split (21 / 9 subjects) | **95.52 %** | 94.13 % |

| Test subject | 10 | 9 | 12 | 20 | 4 | 18 | 2 | 13 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy (logistic) | **86.4** | 91.3 | 94.4 | 95.5 | 96.2 | 96.4 | 99.0 | 99.1 | 99.5 |

| True \ predicted | sitting | standing | others |
|---|---:|---:|---:|
| sitting | 430 | **58** | 3 |
| standing | **14** | 518 | 0 |

| New user's labelled windows per activity | 0 | 2 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| Accuracy on the user's other windows | 94.05 % | 94.00 % | 94.05 % | 94.00 % | 94.48 % |

- **Shuffling hides most of the error**: 0.8 % of windows wrong for LightGBM, against 4.6 % on unseen subjects.
- **The ranking of models flips.** LightGBM is best when the test person is in training; logistic regression is best on new people.
- **The average hides users.** Subject 10 is at 86 %; four of nine subjects are below 96 %.
- **Sitting vs standing** makes 72 of the 132 errors: with the phone on the waist the two postures look almost the same.
- **Enrolment does not help.** Adding up to 27 s per activity of the new user's own data leaves accuracy at 94 %; giving those windows 20 or 100 times the weight makes it slightly worse (93.5 to 94.1 %). The errors are not a simple per-user offset.

---

## Visual Evidence

<p align="center"><img src="images/harsm_validation_schemes.png" width="80%"/></p>
<p align="center"><img src="images/harsm_subject_accuracy.png" width="75%"/></p>
<p align="center"><img src="images/harsm_calibration_curve.png" width="75%"/></p>

---

## Limits

- 30 volunteers aged 19 to 48, in a lab protocol: real users, positions of the phone and activities differ more.
- The features were engineered by the dataset authors; models on the raw inertial signals are not tested here.
- The enrolment test uses the first windows of each activity, so the k = 20 case shares one overlapping window with the evaluation windows per activity segment.

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py (about 10 minutes, downloads the 61 MB archive the first time)
python -m pytest -q             # 8 tests
```

The archive is downloaded to `data/raw/` (not committed). The notebook `notebooks/harsm_activity_recognition_study.ipynb` runs the pipeline and shows every table and figure.

---

## Project Structure

```text
HARSM/
├── main.py
├── src/
│   ├── core/            # config, contracts
│   ├── ingestion/       # archive download, unique feature names, subjects and splits
│   ├── modeling/        # logistic regression, LightGBM
│   ├── evaluation/      # three schemes, per-subject accuracy, confusion, enrolment
│   └── visualization/
├── notebooks/
├── artifacts/results.json
├── tests/
└── images/
```

---

## Conclusion

For anything worn or used by a person, the unit of validation is the person. Shuffled windows measure how well the model recognises someone it already knows. On new people the honest figure is 95 to 96 %, the simplest model is the best, and the remaining errors (sitting vs standing) need another signal, not more of the same user's data.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Anguita, Ghio, Oneto, Parra and Reyes-Ortiz (2013), "A Public Domain Dataset for Human Activity Recognition Using Smartphones", ESANN; UCI Machine Learning Repository, id 240, CC BY 4.0.
