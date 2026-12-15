# predict.py
# Step 4 (optional): Use the saved model to predict for one new person

import pandas as pd
import joblib
from config import MODEL_FILE

model = joblib.load(MODEL_FILE)

# Change these numbers to try a different person
new_person = pd.DataFrame([{
    "age": 55, "sex": 1, "cp": 0, "trtbps": 140, "chol": 250,
    "fbs": 0, "restecg": 1, "thalachh": 130, "exng": 1,
    "oldpeak": 1.5, "slp": 1, "caa": 1, "thall": 3,
}])

prediction = model.predict(new_person)[0]
chance = model.predict_proba(new_person)[0][1]

if prediction == 1:
    print("Prediction: Heart disease")
else:
    print("Prediction: No heart disease")
print("Chance of heart disease:", round(chance * 100, 1), "%")
