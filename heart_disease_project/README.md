# Heart Disease Prediction - Random Forest

Predicts heart disease (`output`: 1 = disease, 0 = no disease) from the `heart.csv` data.

## Folder structure

```
heart_disease_project/
├── data/
│   ├── heart.csv                    original data
│   ├── heart_cleaned.csv            after cleaning
│   ├── train.csv / test.csv         80% / 20% split
│   └── train_augmented_smote.csv    training data balanced with SMOTE
├── src/
│   ├── config.py                    paths and settings
│   ├── clean_data.py                step 1: cleaning
│   ├── train_model.py               step 2: split + SMOTE + Random Forest
│   ├── evaluate_model.py            step 3: results + figures
│   └── predict.py                   step 4: predict a new person
├── figures/                         all charts + results.txt
├── model/                           random_forest_model.pkl
├── main.py                          runs steps 1-3 together
├── requirements.txt                 packages needed
├── .env                             settings (random seed, test size, trees)
└── venv/                            virtual environment (create it yourself, see below)
```

## How to run (Windows)

Open Command Prompt / PowerShell inside the project folder:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Mac / Linux: use `source venv/bin/activate` instead of `venv\Scripts\activate`.

To predict for a new person: `python src/predict.py` (edit the numbers inside first).

## What was done to the data

1. Removed 1 duplicate row.
2. Fixed wrong values: `caa = 4` and `thall = 0` are not valid, so they were replaced with the most common value.
3. Clipped outliers (IQR rule) in age, trtbps, chol, thalachh, oldpeak.
4. Split into train and test **before** SMOTE.
5. Applied SMOTE on the training data only, so the test results stay honest.

## Column meaning

age, sex, cp (chest pain type), trtbps (resting blood pressure), chol (cholesterol),
fbs (fasting blood sugar > 120), restecg (resting ECG), thalachh (max heart rate),
exng (exercise angina), oldpeak (ST depression), slp (slope), caa (major vessels), thall (thalassemia).
