# evaluate_model.py
# Step 3: Test the saved model and save all figures in the figures folder

import os
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")   # lets us save figures without opening a window
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_curve, roc_auc_score,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_score

from config import (CLEAN_FILE, TRAIN_FILE, TEST_FILE, MODEL_FILE,
                    FIGURES_DIR, RANDOM_STATE, TARGET, RAW_FILE)

# 1. Load everything
model = joblib.load(MODEL_FILE)
raw = pd.read_csv(RAW_FILE)
clean = pd.read_csv(CLEAN_FILE)
train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]
X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

# 2. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 3. Print results
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("ROC AUC      :", round(roc_auc_score(y_test, y_prob), 3))
print()
print(classification_report(y_test, y_pred, target_names=["No disease", "Disease"]))

cv_scores = cross_val_score(model, clean.drop(columns=[TARGET]), clean[TARGET],
                            cv=5, scoring="accuracy")
print("5-fold cross-validation accuracy:", round(cv_scores.mean(), 3),
      "+/-", round(cv_scores.std(), 3))

# Save the results as a text file too
with open(os.path.join(FIGURES_DIR, "results.txt"), "w") as f:
    f.write("Test accuracy: " + str(round(accuracy_score(y_test, y_pred), 3)) + "\n")
    f.write("ROC AUC: " + str(round(roc_auc_score(y_test, y_prob), 3)) + "\n")
    f.write("5-fold CV accuracy: " + str(round(cv_scores.mean(), 3)) + "\n\n")
    f.write(classification_report(y_test, y_pred, target_names=["No disease", "Disease"]))

# ---------- FIGURES ----------

# Figure 1: How many people have / do not have heart disease (before and after cleaning)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
sns.countplot(x=raw[TARGET], ax=axes[0], color="teal")
axes[0].set_title("Raw data classes")
sns.countplot(x=train[TARGET], ax=axes[1], color="teal")
axes[1].set_title("Training data (before SMOTE)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "01_class_balance.png"), dpi=150)
plt.close()

# Figure 2: Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(clean.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "02_correlation_heatmap.png"), dpi=150)
plt.close()

# Figure 3: Age distribution by output
plt.figure(figsize=(7, 4))
sns.histplot(data=clean, x="age", hue=TARGET, kde=True, palette="Set2")
plt.title("Age distribution")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "03_age_distribution.png"), dpi=150)
plt.close()

# Figure 4: Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["No disease", "Disease"])
disp.plot(cmap="Blues")
plt.title("Confusion matrix (test data)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "04_confusion_matrix.png"), dpi=150)
plt.close()

# Figure 5: Feature importance (which columns matter most)
importance = pd.Series(model.feature_importances_, index=X_train.columns)
importance = importance.sort_values()
plt.figure(figsize=(7, 5))
importance.plot(kind="barh", color="teal")
plt.title("Feature importance")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "05_feature_importance.png"), dpi=150)
plt.close()

# Figure 6: ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label="Random Forest (AUC = " + str(round(roc_auc_score(y_test, y_prob), 2)) + ")")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "06_roc_curve.png"), dpi=150)
plt.close()

print("\nFigures saved in:", FIGURES_DIR)
