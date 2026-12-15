# clean_data.py
# Step 1: Clean the raw data and save it as heart_cleaned.csv

import pandas as pd
from config import RAW_FILE, CLEAN_FILE, TARGET

# 1. Load the data
df = pd.read_csv(RAW_FILE)
print("Original shape:", df.shape)

# 2. Check missing values
print("Missing values:", df.isnull().sum().sum())
df = df.dropna()

# 3. Remove duplicate rows
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

# 4. Fix wrong values
# In this dataset, caa should be 0-3 (but 4 appears) and thall should be 1-3 (but 0 appears).
# These are mistakes, so we replace them with the most common value (mode).
df.loc[df["caa"] == 4, "caa"] = df["caa"].mode()[0]
df.loc[df["thall"] == 0, "thall"] = df["thall"].mode()[0]

# 5. Handle outliers in number columns
# We "clip" the extreme values, so very big or very small numbers do not confuse the model.
number_columns = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
for col in number_columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    df[col] = df[col].clip(low, high)

# 6. Save the clean data
df = df.reset_index(drop=True)
df.to_csv(CLEAN_FILE, index=False)

print("Cleaned shape:", df.shape)
print("Class counts:")
print(df[TARGET].value_counts())
print("Saved:", CLEAN_FILE)
