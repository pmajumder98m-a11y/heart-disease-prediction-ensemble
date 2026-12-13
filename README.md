# Heart Disease Prediction: RF, GB, LR and an Average Ensemble

Heart disease risk prediction from 13 clinical attributes using **random forest (RF)**, **gradient boosting (GB)** and **logistic regression (LR)**, plus an **average ensemble** of the three models. Includes 10-fold cross-validation, a leakage check for duplicated records, and a **Flask web app** that returns a high-risk / low-risk verdict.

> Research prototype for decision support. **Not a medical device.**

<p align="center">
  <img src="screenshots/result_high_risk.png" alt="High-risk prediction result" width="850">
</p>

## Highlights

- Three models compared on **66:34, 80:20 and 50:50** splits (nine result tables) and on **10-fold cross-validation**.
- Metrics: accuracy, sensitivity, specificity, precision, F1, Cohen's kappa, AUC / ROC.
- Average ensemble: mean of the three predicted probabilities, decision threshold **0.64**.
- Duplicate-record analysis: results on the full file *and* on unique records.
- Web app: enter 13 values, get a verdict plus each model's probability.

## Results

**Hold-out accuracy on the full file (1,888 records)**

| Model | 66:34 | 80:20 | 50:50 |
|---|---|---|---|
| Random forest | 96.26% | 97.88% | 94.92% |
| Gradient boosting | 89.25% | 93.39% | 89.19% |
| Logistic regression | 71.03% | 72.75% | 74.26% |

**10-fold cross-validation, same folds**

| Data | Model | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|
| Full file (1,888) | Random forest | 97.14% | 97.40% | 96.75% | 99.74% |
| Full file (1,888) | Average ensemble (0.64) | 93.64% | 89.93% | 97.52% | 98.96% |
| Unique records (602) | Random forest | 81.23% | 78.43% | 84.00% | 89.12% |
| Unique records (602) | Average ensemble (0.64) | 77.26% | 62.53% | 91.43% | 87.93% |

## Important finding: duplicated records

1,286 of the 1,888 rows are exact duplicates (602 unique). Random splits then put copies of the same patient in both training and test sets, which **inflates accuracy**. The model ranking (RF > GB > LR) is unchanged on unique records, but treat the 93-98% figures as an upper bound and about 77-82% as the realistic estimate.

The 0.64 threshold also trades sensitivity for specificity. For screening, a threshold around 0.50-0.55 misses fewer patients.

## Project structure

```
heart-disease-prediction/
├── app.py                 # Flask server (route /predict_and_store)
├── train_model.py         # trains the models, saves ensemble_models.pkl
├── templates/index.html   # patient data form + result card
├── data/                  # dataset (see Data section)
├── notebooks/             # analysis notebook (Colab export)
├── results/               # tables and plots
├── screenshots/           # app screenshots
├── paper/                 # research paper (PDF)
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train_model.py           # creates ensemble_models.pkl
python app.py                   # open http://127.0.0.1:5000
```

## Input fields

| Field | Meaning |
|---|---|
| age, sex | Age in years; 1 = male, 0 = female |
| cp | Chest pain type (0-3) |
| trestbps, chol | Resting blood pressure (mm Hg), cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl (1 = true) |
| restecg | Resting ECG result (0-2) |
| thalachh | Maximum heart rate achieved |
| exang | Exercise-induced angina (1 = yes) |
| oldpeak | ST depression induced by exercise |
| slope, ca, thal | ST slope, number of major vessels, thalassemia code |

## Screenshots

**1. Patient data entry form.** Enter the 13 clinical values; the browser checks that every field is filled.

<img src="screenshots/form.png" alt="Patient data entry form" width="800">

**2. High-risk result.** The average of the three model probabilities (0.8524) is above the 0.64 threshold, so the verdict is "YES - High Risk of Heart Disease".

<img src="screenshots/result_high_risk.png" alt="High-risk prediction result" width="800">

**3. Low-risk result.** The average probability (0.0654) is below the threshold, so the verdict is "NO - Low Risk of Heart Disease".

<img src="screenshots/result_low_risk.png" alt="Low-risk prediction result" width="800">

## Data

The dataset has 13 attributes plus a binary `target`. Dataset and code links: see the paper. Check the source's licence before redistributing the CSV.

`collected_patient_data.csv` stores values entered in the web app. It is git-ignored; do not commit real patient data.

## Limitations

- Many duplicated records in the dataset (see above).
- Default hyper-parameters, one random seed, no nested cross-validation.
- No external validation on an independent hospital population.
- The form restricts `slope` to 0-2, although the data also has the value 3.

## Paper

Full write-up: [`paper/`](paper/). Project carried out under the guidance of Prof. Sulekha Das.

## License

Choose a license (for example MIT) and add a `LICENSE` file.

## Author

Prapti Majumder, Techno India Engineering and Management
