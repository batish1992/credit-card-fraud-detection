![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployment-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-red)

# Credit Card Fraud Detection with Model Deployment

AI/ML Specialisation Capstone Project — FinTech / Risk Analytics domain.

## Problem Statement

Financial institutions must identify fraudulent credit card transactions quickly while minimizing false positives for legitimate customers. This project develops, evaluates, and deploys multiple machine learning models on a highly imbalanced dataset to build a real-time fraud detection system.

## Dataset

- **Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 492 fraudulent (~0.17%)
- **Features:** `Time`, `V1`–`V28` (PCA-anonymized), `Amount`, `Class` (target)

## Models Evaluated

The following models were implemented and compared:

- Logistic Regression (Class Weights)
- Random Forest (Class Weights)
- Multi-Layer Perceptron (MLP)
- XGBoost (Scale Positive Weight)
- Random Forest + SMOTE
- XGBoost + SMOTE

Model selection was based on Precision, Recall, F1-score, PR-AUC, ROC-AUC, threshold optimization, and deployment suitability.

### Downloading the dataset
```bash
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d ./data
```
(Requires a Kaggle account and API token — see [Kaggle API docs](https://www.kaggle.com/docs/api).)

## Project Structure
```
notebooks/ → Full EDA, preprocessing, modeling, and evaluation notebook
models/ → All trained model artifacts and the fitted scaler
deployment/ → FastAPI scoring service
reports/ → Model evaluation report
presentation/ → Final presentation deck
```
## Methodology Summary

1. **EDA** — Identified severe class imbalance (~0.17% fraud), analyzed transaction amount and hourly patterns, and confirmed that PCA-transformed features exhibit minimal multicollinearity.

2. **Preprocessing** — Removed 1,081 duplicate rows to prevent data leakage, engineered the `Hour` feature from `Time`, performed a stratified 70/15/15 train/validation/test split, and scaled `Amount` and `Hour` using `RobustScaler` fitted only on the training data.

3. **Model Development** — Trained Logistic Regression, Random Forest, MLP (TensorFlow/Keras), and XGBoost using class-weighting techniques to address severe class imbalance.

4. **Threshold Optimization** — Optimized the classification threshold for each model using the validation dataset to maximize the F1-score instead of using the default threshold of 0.5.

5. **SMOTE Evaluation** — SMOTE was additionally tested on Random Forest and XGBoost (in place of class weighting) as a direct comparison. Random Forest + SMOTE showed a marginally higher validation PR-AUC (0.8409 vs. 0.8344), but after threshold tuning, the original class-weighted Random Forest still achieved the best F1 (0.87) and recall (0.80) of all six model variants tested, confirming the original model selection.

6. **Deployment** — Deployed the selected Random Forest model as a FastAPI REST API. The deployment reproduces the complete preprocessing pipeline and returns both fraud probability and the final prediction using the optimized threshold.


## Results (Test Set)

| Metric | Value |
|---|---|
| PR-AUC | 0.7987 |
| ROC-AUC | 0.9350 |
| Precision (Fraud) | 0.85 |
| Recall (Fraud) | 0.79 |
| F1 (Fraud) | 0.82 |
| Avg. inference latency | 44.06 ms |

## Final Model Selection

Although six model configurations were evaluated, the **Random Forest model trained with class weighting** was selected for deployment because it achieved the strongest overall balance between Precision, Recall, and F1-score.

Additional SMOTE experiments were conducted with Random Forest and XGBoost. While SMOTE slightly improved certain individual metrics, it did not improve the overall performance of the baseline Random Forest model.

## Running the API locally

```bash
cd deployment
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open `http://127.0.0.1:8000/docs` to test the `/predict` endpoint interactively.

### Example request
```json
POST /predict
{
  "Time": 32400.0,
  "V1": -0.557, "V2": -0.382, "V3": 1.733, "V4": -1.054, "V5": -0.988,
  "V6": 0.570, "V7": -0.014, "V8": 0.281, "V9": -1.445, "V10": 0.325,
  "V11": 1.068, "V12": -0.886, "V13": -0.741, "V14": 0.024, "V15": 0.863,
  "V16": 1.050, "V17": 0.351, "V18": -0.442, "V19": 1.207, "V20": 0.486,
  "V21": 0.516, "V22": 1.123, "V23": 0.053, "V24": -0.299, "V25": -0.054,
  "V26": 0.006, "V27": 0.080, "V28": 0.102,
  "Amount": 148.00
}
```

### Example response
```json
{
  "fraud_probability": 0.00,
  "is_fraud": false,
  "threshold_used": 0.17,
  "model": "Random Forest"
}
```

## Known Limitations

- PCA-anonymized features (`V1`–`V28`) limit business interpretability of
  individual predictions.
- Model evaluated on historical data; no real-time streaming architecture
  implemented (out of scope per problem statement).
- Minor scikit-learn version mismatch observed between training (1.6.1) and
  deployment (1.8.0) environments — did not affect prediction correctness in
  this project, but production systems should pin exact versions.
- System is intended to support human fraud analysts via risk scoring, not
  to serve as an autonomous approve/deny decision system.

## Responsible Use

This model should be used to flag transactions for human review, not to
make automated adverse decisions against customers, consistent with
responsible AI practices for fraud detection systems.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- XGBoost
- Imbalanced-learn (SMOTE)
- FastAPI
- Uvicorn
- Joblib
- Matplotlib
- Seaborn
