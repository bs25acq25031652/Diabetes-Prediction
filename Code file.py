import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

SEED = 42

# ---------- 1. LOAD AND CLEAN ----------
df = pd.read_excel("MLNN_assignment_data_2026A.xlsx", header=1)
df.columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
              "Insulin", "BMI", "Pedigree", "Age", "Outcome"]

def to_number(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().strip('"').strip().lower()
    if s in ("", "?", "missing"):
        return np.nan
    if s == "zero":
        return 0.0
    return float(re.sub(r"\s*(mg/dl|mmhg|kg/m2)$", "", s).replace(",", "."))

features = list(df.columns[:-1])
for c in features:
    df[c] = df[c].map(to_number)

labels = {"1": 1, "true": 1, "yes": 1, "pos": 1, "positive": 1,
          "0": 0, "false": 0, "no": 0, "neg": 0, "negative": 0}
df["Outcome"] = df["Outcome"].astype(str).str.strip().str.lower().map(labels).astype(int)
df = df.drop_duplicates().reset_index(drop=True)

zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[zero_invalid] = df[zero_invalid].replace(0, np.nan)
df.loc[df["BloodPressure"] < 0, "BloodPressure"] = np.nan
df.loc[~df["Age"].between(0, 120), "Age"] = np.nan
df.to_csv("cleaned_data.csv", index=False)

# ---------- 2. EDA PLOTS ----------
counts = df["Outcome"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["No diabetes (0)", "Diabetes (1)"], counts.values)
ax.bar_label(bars)
ax.set(title="Class distribution", ylabel="Number of patients")
fig.tight_layout(); fig.savefig("eda1_classes.png", dpi=200)

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, c in zip(axes.flat, features):
    for k, name in [(0, "No diabetes"), (1, "Diabetes")]:
        ax.hist(df.loc[df.Outcome == k, c].dropna(), bins=25, alpha=0.6, label=name)
    ax.set(title=c, xlabel=c, ylabel="Count")
axes[0, 0].legend()
fig.suptitle("Feature distributions by class")
fig.tight_layout(); fig.savefig("eda2_distributions.png", dpi=200)

corr = df.corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im); ax.set_title("Correlation matrix")
fig.tight_layout(); fig.savefig("eda3_correlation.png", dpi=200)
plt.close("all")

# ---------- 3. MODELS, TUNING, TWO SPLITS ----------
X, y = df[features], df["Outcome"]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

models = {
    "RandomForest": (
        RandomForestClassifier(random_state=SEED),
        {"model__n_estimators": [100, 200, 400],
         "model__max_depth": [3, 5, 8, None],
         "model__min_samples_leaf": [1, 3, 5, 10],
         "model__max_features": ["sqrt", 0.5],
         "model__class_weight": [None, "balanced"]}),
    "XGBoost": (
        XGBClassifier(random_state=SEED, eval_metric="logloss"),
        {"model__n_estimators": [50, 100, 200, 400],
         "model__learning_rate": [0.01, 0.05, 0.1],
         "model__max_depth": [2, 3, 4, 5],
         "model__subsample": [0.7, 0.85, 1.0],
         "model__colsample_bytree": [0.7, 0.85, 1.0],
         "model__scale_pos_weight": [1, 500 / 268]}),
}

def scores(m, X_te, y_te):
    p = m.predict(X_te)
    return {"accuracy": accuracy_score(y_te, p),
            "precision": precision_score(y_te, p),
            "recall": recall_score(y_te, p),
            "f1": f1_score(y_te, p),
            "roc_auc": roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])}

results = []
for test_size in [0.2, 0.3]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED)
    split = f"{round((1 - test_size) * 100)}-{round(test_size * 100)}"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, (name, (model, grid)) in zip(axes, models.items()):
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])

        base = pipe.fit(X_tr, y_tr)
        results.append({"split": split, "model": name, "stage": "default",
                        "cv_f1": np.nan, **scores(base, X_te, y_te)})

        search = RandomizedSearchCV(pipe, grid, n_iter=30, scoring="f1", cv=cv,
                                    random_state=SEED, n_jobs=-1)
        search.fit(X_tr, y_tr)
        results.append({"split": split, "model": name, "stage": "tuned",
                        "cv_f1": search.best_score_,
                        **scores(search.best_estimator_, X_te, y_te)})
        print(split, name, search.best_params_)

        ConfusionMatrixDisplay.from_estimator(
            search.best_estimator_, X_te, y_te, ax=ax, colorbar=False,
            display_labels=["No", "Yes"])
        ax.set_title(f"{name} ({split})")

    fig.tight_layout(); fig.savefig(f"confusion_{split}.png", dpi=200)
    plt.close("all")

results = pd.DataFrame(results)
results.to_csv("results.csv", index=False)
print(results.round(3).to_string(index=False))

# ---------- 4. METRIC vs BOOSTING ROUND / NUMBER OF TREES ----------
# Uses a validation set taken from the training data, not the test set
X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_a, X_v, y_a, y_v = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr,
                                      random_state=SEED)
imp = SimpleImputer(strategy="median")
X_a, X_v = imp.fit_transform(X_a), imp.transform(X_v)

xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3,
                    eval_metric="logloss", random_state=SEED)
xgb.fit(X_a, y_a, eval_set=[(X_a, y_a), (X_v, y_v)], verbose=False)
hist = xgb.evals_result()

trees = range(10, 301, 10)
rf = RandomForestClassifier(warm_start=True, max_depth=5, random_state=SEED)
train_f1, val_f1 = [], []
for n in trees:
    rf.set_params(n_estimators=n).fit(X_a, y_a)
    train_f1.append(f1_score(y_a, rf.predict(X_a)))
    val_f1.append(f1_score(y_v, rf.predict(X_v)))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.plot(hist["validation_0"]["logloss"], label="Train")
a.plot(hist["validation_1"]["logloss"], label="Validation")
a.set(title="XGBoost", xlabel="Boosting round", ylabel="Log loss"); a.legend()
b.plot(trees, train_f1, label="Train")
b.plot(trees, val_f1, label="Validation")
b.set(title="Random Forest", xlabel="Number of trees", ylabel="F1 score"); b.legend()
fig.tight_layout(); fig.savefig("learning_curves.png", dpi=200)
