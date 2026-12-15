# train_model.py
# Step 2: Split data, balance it with SMOTE, train Random Forest, save the model

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE

from config import (CLEAN_FILE, TRAIN_FILE, TEST_FILE, AUGMENTED_FILE,
                    MODEL_FILE, RANDOM_STATE, TEST_SIZE, N_TREES, TARGET)

# 1. Load the cleaned data
df = pd.read_csv(CLEAN_FILE)

X = df.drop(columns=[TARGET])   # input columns
y = df[TARGET]                  # answer column

# 2. Split into train (80%) and test (20%)
# stratify=y keeps the same class ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# Save train and test files
pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE, index=False)
pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE, index=False)

print("Train class counts BEFORE SMOTE:")
print(y_train.value_counts().to_dict())

# 3. SMOTE (data augmentation)
# SMOTE makes new "synthetic" rows for the smaller class so both classes become equal.
# IMPORTANT: we use SMOTE only on the TRAIN data, never on the test data.
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("Train class counts AFTER SMOTE:")
print(y_train_smote.value_counts().to_dict())

# Save the augmented training data
augmented = pd.concat([X_train_smote, y_train_smote], axis=1)
augmented.to_csv(AUGMENTED_FILE, index=False)

# 4. Train Random Forest
model = RandomForestClassifier(
    n_estimators=N_TREES,   # number of trees
    max_depth=6,            # limit tree depth so it does not memorize the data
    min_samples_leaf=3,
    random_state=RANDOM_STATE,
)
model.fit(X_train_smote, y_train_smote)

# 5. Quick accuracy check
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))
print("Train accuracy:", round(train_acc, 3))
print("Test accuracy :", round(test_acc, 3))

# 6. Save the model
joblib.dump(model, MODEL_FILE)
print("Model saved:", MODEL_FILE)
