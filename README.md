# Fake Job Posting Detection — Project Package (v2, robust build)

This version fixes the version-mismatch errors from before by removing the
fragile pickle/joblib dependency for the deployed prediction system. The
model and preprocessing weights are now stored as plain JSON / XGBoost's
native format, so it works regardless of which scikit-learn/xgboost version
is installed on your machine.

## What's included

| File | Purpose |
|---|---|
| `Fake_Job_Posting_Detection.ipynb` | Full training notebook: EDA → preprocessing → feature engineering → 8 model variants trained & tuned → evaluation → interpretability. |
| `fake_job_postings.csv.zip` | The dataset (17,880 job postings). Extract it — the notebook reads `fake_job_postings.csv` from the same folder. |
| `predict_job_posting.py` | **Final, standalone prediction system.** No scikit-learn/joblib needed to run it — only numpy, scipy, xgboost, nltk, beautifulsoup4. |
| `models/` (inside `models.zip`) | Just 2 files now: `final_model.json` (XGBoost, native format) and `artifacts.json` (TF-IDF vocabulary + idf weights + scaler factors, plain JSON). |
| `model_comparison.csv` | Final metrics table for all 8 model variants. |
| `requirements.txt` | All libraries used, with minimum versions (not exact pins, so installs reliably). |

## Folder structure (IMPORTANT — this fixes the earlier errors)

```
Fake Job Posting Detection\
├── predict_job_posting.py
├── Fake_Job_Posting_Detection.ipynb
├── fake_job_postings.csv          (after extracting the zip)
├── model_comparison.csv
├── requirements.txt
└── models\                         (after extracting models.zip — must be DIRECTLY here, not models\models\)
    ├── final_model.json
    └── artifacts.json
```

After extracting `models.zip`, **check that `models\final_model.json` and `models\artifacts.json` are directly inside the `models` folder** — not nested one level deeper (`models\models\...`). If you see double nesting, move the inner files up one level.

## Setup (recommended: use a virtual environment to avoid conflicts)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## Run the prediction system

```powershell
python predict_job_posting.py
```

Expected output (3 unseen test postings):
```
Test Case 1: Data Entry Clerk - Work From Home, No Experience
 -> {'label': 'Fraudulent', 'fraud_probability': 0.9975, ...}

Test Case 2: Senior Software Engineer
 -> {'label': 'Legitimate', 'fraud_probability': 0.0016, ...}

Test Case 3: Mystery Shopper Needed Urgently
 -> {'label': 'Fraudulent', 'fraud_probability': 0.7356, ...}
```

To classify your own posting:
```python
from predict_job_posting import predict_job_posting

result = predict_job_posting(
    title="...", description="...", company_profile="", requirements="", benefits="",
    telecommuting=0, has_company_logo=1, has_questions=0,
)
print(result)
```

## Run the notebook (optional — only if you want to retrain from scratch)
1. Extract `fake_job_postings.csv.zip` next to the notebook.
2. `pip install -r requirements.txt` (installs the extra training-only libraries too).
3. Open in Jupyter / VS Code / Colab and run all cells (~5–6 minutes; XGBoost + SVM grid search are the slow steps).

## Headline results
- **Best balanced model:** Tuned Linear SVM — F1 = 0.854, Precision = 97%, Recall = 76%
- **Deployed model:** XGBoost — F1 = 0.838, Precision = 87%, Recall = 81% (chosen for higher recall — missing a real scam is costlier than one extra false alarm)

## Known limitations
- Dataset is English-only, 2012–2014 postings — newer/non-English scam patterns aren't represented.
- Text-pattern based — doesn't verify company identity or facts.
- ~19–24% of real fraud cases are still missed by the best models — use as a human-review support tool, not a fully automated filter.
