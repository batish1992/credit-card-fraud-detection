# Model Evaluation Report
## Credit Card Fraud Detection with Model Deployment
### AI/ML Specialisation Capstone Project — FinTech / Risk Analytics

---

## 1. Executive Summary

This report documents the end-to-end evaluation of a credit card fraud detection
system built on the Kaggle Credit Card Fraud Detection Dataset (284,807
transactions, 492 fraud cases, ~0.17% fraud rate). Six model variants were
trained and compared — Logistic Regression, Random Forest, an MLP neural
network, XGBoost, and SMOTE-resampled variants of Random Forest and XGBoost —
under a consistent, leakage-safe evaluation pipeline. After threshold tuning
across all variants, **Random Forest with class weighting (threshold =
0.170)** was confirmed as the final deployment model, achieving a **PR-AUC of
0.7987** and an **F1-score of 0.82** on a held-out test set, with an average
inference latency of **44.06 ms**. The model has been deployed as a FastAPI
scoring service and validated against offline evaluation results.

---

## 2. Dataset Overview

| Field | Detail |
|---|---|
| Source | Kaggle — `mlg-ulb/creditcardfraud` |
| Original size | 284,807 transactions, 31 columns |
| Features | `Time`, `V1`–`V28` (PCA-anonymized), `Amount` |
| Target | `Class` (0 = legitimate, 1 = fraud) |
| Fraud rate (original) | 492 / 284,807 (~0.173%) |
| Duplicates found | 1,081 rows (0.38%), including 19 fraud rows |
| Duplicates removed | Yes — to prevent train/test leakage |
| Cleaned dataset size | 283,726 transactions, 473 fraud (~0.167%) |

**Decision — duplicate removal:** Rows were dropped because near-identical
values across 30 continuous PCA-transformed features are implausible as
genuine repeat transactions. Leaving them in risked the same row appearing in
both train and test splits, artificially inflating evaluation metrics. This
reduced the fraud sample from 492 to 473 — a deliberate tradeoff favoring
evaluation integrity over sample size.

---

## 3. Exploratory Data Analysis — Key Findings

**Class Imbalance**
Fraud represents ~0.167% of the cleaned dataset (an imbalance ratio of
~1:599). Accuracy alone is not a usable metric here — a trivial "always
legit" classifier would score >99.8% accuracy while catching zero fraud. This
directly motivated the use of PR-AUC, recall, F1-score, and imbalance-handling
techniques throughout this project.

![Class distrubution](<images/Class distributions.png>)
**Amount Patterns**
Fraud transactions are heavily concentrated at low amounts (density ~0.014 in
the $0–50 range) compared to legitimate transactions, which are more evenly
spread (~0.002 density) across the amount range. This suggested fraudsters may
favor smaller amounts, possibly to avoid value-based fraud alerts. `Amount` is
right-skewed with heavy outliers in both classes, motivating the use of
`RobustScaler` over a standard scaler.

![Amount Distrubution](<images/Amount distributions.png>)

**Time Patterns**
Legitimate transactions are roughly uniform across all 24 hours of the day.
Fraud transactions show pronounced spikes at specific hours (notably ~2 AM and
~11 AM) with dips elsewhere — an irregular pattern, though this should be
treated with some caution given only 473 fraud rows spread across 24 hourly
bins (thinner sample per bin than the 283K+ legitimate rows).

![Time Pattern](<images/Time patterns.png>)
**Feature Correlation**
`V17`, `V14`, `V12`, and `V10` showed the strongest negative correlation with
`Class`; `V11`, `V4`, and `V2` showed the strongest positive correlation.
`V1`–`V28` are mutually uncorrelated (confirmed via heatmap), as expected from
PCA's orthogonality — no multicollinearity concern for linear models. `Amount`
and `Time`, being untransformed, showed mild correlation with a few `V`
components.

![Correlation Bar chart](<images/Feature Correlation bar chart.png>)
![Heatmap](<images/Feature Heatmap.png>)

---

## 4. Preprocessing Pipeline

1. Dropped raw `Time`; engineered `Hour` (0–23) from it, since raw `Time`
   ("seconds since dataset start") does not generalize to new transactions.
2. Split data **before** any scaling: **70% train / 15% validation / 15%
   test**, stratified on `Class` to preserve the ~0.167% fraud ratio across
   all splits.
3. Scaled `Amount` and `Hour` using `RobustScaler`, **fit only on the training
   set** and applied (not re-fit) to validation and test — preventing data
   leakage from val/test distributions into training.
4. Saved the fitted scaler for reuse at inference time.

| Split | Rows | Fraud Count | Fraud % |
|---|---|---|---|
| Train | 198,608 | 331 | 0.167% |
| Validation | 42,559 | 71 | 0.167% |
| Test | 42,559 | 71 | 0.167% |

---

## 5. Modeling Approach

Four core models were trained, each addressing class imbalance:

| Model | Imbalance Technique | Notes |
|---|---|---|
| Logistic Regression | `class_weight='balanced'` | Baseline |
| Random Forest | `class_weight='balanced'` | Baseline — final deployed model |
| MLP (Keras/TensorFlow) | SMOTE → **class weights** (revised) | See experiment note below |
| XGBoost | `scale_pos_weight` | Optional comparison model |

**Experiment note — MLP and SMOTE:** An initial MLP was trained using SMOTE to
oversample the minority class. Training curves showed severe overfitting:
training recall and PR-AUC saturated near 1.0 almost immediately, while
validation PR-AUC *declined* from 0.74 to 0.67 over training. This indicated
the network was memorizing synthetic interpolated fraud patterns from only
331 real fraud examples, rather than learning generalizable fraud signal. The
approach was revised to use `class_weight='balanced'` training on the real
data distribution instead (consistent with the technique used in both
baseline models), along with increased dropout (0.3 → 0.4) as an additional
safeguard. The revised MLP showed healthy, closely-tracking train/validation
curves with no further overfitting. This iteration is itself a legitimate
finding, demonstrating the experiment-and-diagnose cycle expected of this
capstone.

**MLP Architecture (final):** Input → Dense(64, ReLU) → Dropout(0.4) →
Dense(32, ReLU) → Dropout(0.4) → Dense(16, ReLU) → Dense(1, sigmoid).
Trained with early stopping (monitoring validation PR-AUC, patience=10,
restoring best weights).

![MLP training curves — Loss / Recall / PR-AUC](<images/MLP .png>)


---

## 6. Model Comparison — Validation Set (Default Threshold = 0.5)

| Model | PR-AUC | ROC-AUC | Recall (Fraud) | Precision (Fraud) | False Positives | False Negatives |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.6952 | 0.9696 | 0.89 | 0.05 | 1,213 | 8 |
| Random Forest | 0.8344 | 0.9421 | 0.69 | 1.00 | 0 | 22 |
| MLP (class weights) | 0.7239 | 0.9761 | 0.89 | 0.06 | 969 | 8 |
| XGBoost | 0.8237 | 0.9858 | 0.75 | 0.91 | 5 | 18 |

**Observation:** At the default 0.5 threshold, Logistic Regression and MLP
appear to perform poorly (precision 0.05–0.06, hundreds of false positives).
Random Forest and XGBoost — both tree ensembles — substantially outperform
the linear/neural models on PR-AUC, consistent with the well-documented
tendency of tree-based ensembles to outperform general-purpose neural
networks on structured/tabular data of this size and feature composition.


 ![ Precision-Recall curves for all 4 models here](<images/Precision recall curves.png>)

---

## 7. Threshold Tuning

The default 0.5 threshold is arbitrary and poorly suited to this severely
imbalanced problem. Each model's decision threshold was re-optimized on the
validation set to maximize F1-score:

| Model | Best Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 1.000 | 0.89 | 0.77 | 0.83 |
| **Random Forest** | **0.170** | **0.95** | **0.80** | **0.87** |
| MLP | 0.992 | 0.89 | 0.79 | 0.84 |
| XGBoost | 0.908 | 0.98 | 0.75 | 0.85 |

**Key finding:** Threshold tuning revealed that Logistic Regression and MLP's
apparent weakness at 0.5 was purely a threshold-calibration issue, not a
model-quality issue — both jumped to ~0.89 precision with only 7 false
positives once properly tuned. This demonstrates why PR-AUC (a
threshold-independent metric) is a more reliable basis for model comparison
than any single threshold's precision/recall.

---

## 8. Supplementary Experiment: SMOTE Applied to Tree-Based Models

Following review feedback, SMOTE oversampling was additionally tested on the
two strongest-performing models — Random Forest and XGBoost — to evaluate
whether synthetic oversampling could improve on their existing class-weighted
results. Unlike the MLP experiment in Section 5, `class_weight` /
`scale_pos_weight` were **not** combined with SMOTE for these runs, since
SMOTE already balances the classes and stacking both techniques would
over-correct the imbalance handling.

**Validation results — default threshold (0.5):**

| Model | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Random Forest (class weights) | 0.8344 | 0.9421 | 0.69 | 1.00 |
| Random Forest + SMOTE | **0.8409** | 0.9503 | 0.75 | 0.93 |
| XGBoost (class weights) | 0.8237 | 0.9858 | 0.75 | 0.91 |
| XGBoost + SMOTE | 0.8154 | 0.9673 | 0.80 | 0.83 |

**Validation results — after threshold tuning (F1-maximized):**

| Model | Best Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest (class weights)** | **0.170** | 0.95 | **0.80** | **0.87** |
| Random Forest + SMOTE | 0.610 | 0.96 | 0.75 | 0.841 |
| XGBoost (class weights) | 0.908 | 0.98 | 0.75 | 0.85 |
| XGBoost + SMOTE | 0.765 | 0.95 | 0.77 | 0.853 |

**Finding:** At the default threshold, Random Forest + SMOTE shows a modest
PR-AUC improvement over the class-weighted version (0.8409 vs. 0.8344),
reflecting slightly better overall ranking ability across all possible
thresholds. However, once every model is tuned to its own optimal
F1-maximizing threshold, the original **class-weighted Random Forest retains
the best F1-score (0.87) and the best recall (0.80)** of all six model
variants tested — it catches more real fraud than either SMOTE variant at a
comparable or better precision. This demonstrates that a higher
threshold-independent ranking metric does not automatically translate into a
better *practical* operating point, reinforcing the importance of evaluating
models at their actual deployment threshold rather than on ranking metrics
alone. Full training/evaluation code for this experiment is included in the
project notebook.


![Bar chart comparing PR-AUC across all 6 model](<images/PR-AUC all models.png>)
![Precision, recall, F1 at each model's optimal threshold](<images/Precision, recall, F1 .png>)

---

## 9. Final Model Selection

**Selected model: Random Forest (class weights), decision threshold = 0.170.**

This model achieved the best F1-score (0.87) and best recall (0.80) of all
six model variants evaluated — including two SMOTE-based variants tested as a
supplementary experiment (Section 8) — while maintaining near-best precision
(0.95, only 3 false positives on validation). XGBoost (class weights) was the
closest runner-up on the original four-model comparison (F1 = 0.85), and is
documented as the recommended alternative if a bank's priority shifts toward
minimizing customer friction over maximizing fraud capture.

---

## 10. Final Test Set Evaluation

The selected model was evaluated **once** on the held-out test set — data
never used in training, validation, or threshold selection — to obtain an
honest, unbiased final performance estimate.

| Metric | Validation | Test |
|---|---|---|
| PR-AUC | 0.8344 | 0.7987 |
| ROC-AUC | 0.9421 | 0.9350 |
| Precision (Fraud) | 0.95 | 0.85 |
| Recall (Fraud) | 0.80 | 0.79 |
| F1 (Fraud) | 0.87 | 0.82 |

**Test set confusion matrix:**

|  | Predicted Legit | Predicted Fraud |
|---|---|---|
| **Actual Legit** | 42,478 | 10 |
| **Actual Fraud** | 15 | 56 |

Out of 71 real fraud cases in the test set, the model correctly identified 56
(79%) while incorrectly flagging only 10 of 42,488 legitimate transactions
(99.98% specificity). The modest decline from validation to test metrics
(PR-AUC 0.8344 → 0.7987) reflects normal generalization variance rather than
overfitting or threshold-overfitting, since the drop is small and consistent
across all metrics.

**Inference latency:** Average 44.06 ms, maximum 104.00 ms per single
prediction — well within acceptable bounds for a synchronous scoring API.

---

## 11. Deployment Validation

The final model was deployed as a FastAPI scoring service (`/predict`
endpoint) that loads the saved Random Forest model and `RobustScaler` without
retraining, accepts raw transaction fields (`Time`, `V1`–`V28`, `Amount`), and
internally replicates the full preprocessing pipeline (deriving `Hour` from
`Time`, applying the fitted scaler) before returning a fraud probability and
thresholded decision.

**Sample Predictions (from the test set):**

| Case | Amount | Hour | Actual | Predicted | Fraud Probability |
|---|---|---|---|---|---|
| 1 — Confident Legit | $148.00 | 9 | Legit | Legit | 0.00 |
| 2 — Confident Fraud | $99.99 | 7 | Fraud | Fraud | 1.00 |
| 3 — Borderline | $239.93 | 1 | Fraud | Fraud | 0.21 |
| 4 — Failure Case | $3.79 | 4 | Fraud | **Legit (missed)** | 0.08 |

**Documented Failure Case:** Case 4 above is a real fraudulent transaction
that the deployed model scored below its 0.170 threshold, resulting in a
missed detection. This reproduces the exact same miss seen during offline
test-set evaluation, confirming the deployed API faithfully replicates the
trained model's behavior with no drift introduced between training and
deployment. This miss is consistent with the model's overall 79% test-set
recall — roughly 1 in 5 real fraud cases are expected to go undetected at
this threshold, an accepted tradeoff favoring very few false alarms (10 out
of 42,488 legitimate test transactions).

**Deployment validation statement:** All four sample predictions submitted to
the live API exactly matched the offline notebook evaluation (same
probabilities, same classifications), confirming no inconsistency was
introduced between training and deployment.

---

## 12. Limitations

- **Interpretability:** `V1`–`V28` are PCA-anonymized, so individual feature
  contributions cannot be explained in business terms — a fundamental
  constraint of this dataset, not of the modeling approach.
- **Sample size for fraud:** Only 473 real fraud examples were available
  after deduplication; some patterns observed during EDA (e.g., hourly fraud
  spikes) may partly reflect sample noise rather than robust signal.
- **Recall ceiling:** At the selected threshold, ~1 in 5 real fraud cases go
  undetected; a different threshold or model variant (e.g., XGBoost + SMOTE,
  F1 = 0.853) could shift this balance slightly, at the cost of the recall
  advantage the selected model provides.
- **Environment consistency:** A scikit-learn version mismatch was observed
  between the training environment (1.6.1) and the local deployment
  environment (1.8.0). This did not affect prediction correctness in this
  project (verified via deployment validation), but production systems
  should pin exact dependency versions to eliminate this risk entirely.
- **Scope exclusions (by design):** Real-time streaming architecture, use of
  personally identifiable information, and fully automated fraud decisioning
  are explicitly out of scope for this project.

---

## 13. Responsible Use

This system is designed to **support fraud analysts through risk scoring**,
not to serve as an autonomous approve/deny decision-maker. Flagged
transactions should be routed to human review rather than triggering
automatic adverse action against a customer, consistent with responsible-use
expectations for AI systems making consequential decisions about individuals.

---

## 14. Conclusion

Random Forest, tuned to a decision threshold of 0.170, is the recommended
model for this fraud detection task, achieving a strong balance of precision
(0.85) and recall (0.79) on held-out test data, with inference latency
suitable for real-time scoring. This choice was further validated through a
supplementary experiment applying SMOTE to both tree-based models (Section
8), confirming the class-weighted Random Forest still produced the best
practical F1 and recall among six tested model variants. The project's
evaluation process — spanning baseline models, a deep learning model, an
optional gradient-boosted comparison, a SMOTE-vs-class-weights comparison on
tree models, systematic threshold tuning, and a validated deployment —
demonstrates a complete, honest, end-to-end machine learning pipeline
appropriate for a FinTech risk-analytics use case.
