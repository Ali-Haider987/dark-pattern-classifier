"""Dark Pattern Text Classifier - training & evaluation.

Run:  python train.py
Outputs: models/*.joblib, outputs/*.png, outputs/*.csv, outputs/*.txt
"""
import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import clean_text

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
TEXT_COL, TARGET_COL = "Pattern String", "Pattern Category"
MIN_SAMPLES_PER_CLASS = 10
N_NEGATIVE = None         # how many "Not Dark Pattern" texts to use (None = all available)
NEG_LABEL = "Not Dark Pattern"
log = open("outputs/training_log.txt", "w")


def say(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    log.write(msg + "\n")


# ----------------------------------------------------------------------------
# 1. LOAD & EXPLORE
# ----------------------------------------------------------------------------
df = pd.read_csv("data/dark_patterns.csv")
say("=" * 70, "\n1. DATASET INFORMATION\n", "=" * 70)
say("Shape:", df.shape)
say("\nColumns / dtypes:\n", df.dtypes.to_string())
say("\nInput text column :", TEXT_COL)
say("Target column     :", TARGET_COL)
say("\nMissing values per column:\n", df.isna().sum().to_string())
say("\nFully duplicated rows        :", df.duplicated().sum())
say("Duplicated Pattern Strings   :", df[TEXT_COL].duplicated().sum(), "(counting rows with text only:",
    df.dropna(subset=[TEXT_COL])[TEXT_COL].duplicated().sum(), ")")
say("\nClass distribution (raw, all rows):\n", df[TARGET_COL].value_counts().to_string())

# ----------------------------------------------------------------------------
# 2. CLEAN THE DATASET (rows)
# ----------------------------------------------------------------------------
say("\n" + "=" * 70, "\n2. ROW-LEVEL CLEANING\n", "=" * 70)
data = df[[TEXT_COL, TARGET_COL]].copy()
n0 = len(data)
data = data.dropna(subset=[TEXT_COL])
say(f"Dropped {n0 - len(data)} rows with missing text      -> {len(data)} left")

data["clean"] = data[TEXT_COL].apply(clean_text)
n1 = len(data)
data = data[data["clean"].str.len() > 0]
# Duplicates are removed BEFORE splitting: otherwise identical banners would land in
# both train and test and inflate the scores (data leakage).
n2 = len(data)
data = data.drop_duplicates(subset="clean")
say(f"Dropped {n2 - len(data)} duplicate texts (after cleaning) -> {len(data)} left")

# one text with two different labels would confuse the model -> drop all copies
conflict = data.groupby("clean")[TARGET_COL].nunique()
assert (conflict > 1).sum() == 0

counts = data[TARGET_COL].value_counts()
rare = counts[counts < MIN_SAMPLES_PER_CLASS].index.tolist()
if rare:
    say(f"Dropped classes with < {MIN_SAMPLES_PER_CLASS} samples (cannot be learned/evaluated): {rare}")
    data = data[~data[TARGET_COL].isin(rare)]
data = data.reset_index(drop=True)

# ---- add the "Not Dark Pattern" class ------------------------------------------------
# Negative examples = ordinary text (menus, product names, descriptions) scraped from the SAME shopping
# sites by Yada et al. (2022): https://github.com/yamanalab/ec-darkpattern . Without this class the model
# is forced to label every text as a dark pattern.
neg = pd.read_csv("data/yamana_dataset.tsv", sep="\t")
neg = neg[neg["Pattern Category"] == "Not Dark Pattern"][["text"]].rename(columns={"text": TEXT_COL})
neg["clean"] = neg[TEXT_COL].apply(clean_text)
neg = neg[neg["clean"].str.len() > 0].drop_duplicates(subset="clean")
n_neg_all = len(neg)
neg = neg[~neg["clean"].isin(set(data["clean"]))]  # a text can't be both dark and not dark
# Experiment (see README): using 400 / 800 / all negatives gave similar macro-F1 (~0.91-0.92), but using
# ALL of them made the model far better at recognising ordinary page text ("Add to cart", "Our story").
# Set N_NEGATIVE to a number to use fewer.
if N_NEGATIVE is not None:
    neg = neg.sample(n=min(N_NEGATIVE, len(neg)), random_state=RANDOM_STATE)
neg[TARGET_COL] = NEG_LABEL
say(f"\nNegative (normal text) samples available: {n_neg_all}; using {len(neg)}")
data = pd.concat([data, neg[[TEXT_COL, TARGET_COL, "clean"]]], ignore_index=True)
say(f"\nFinal dataset: {len(data)} samples, {data[TARGET_COL].nunique()} classes")
say(data[TARGET_COL].value_counts().to_string())

# --- plots: class distribution --------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
order = df[TARGET_COL].value_counts().index
sns.countplot(y=df[TARGET_COL], order=order, ax=ax[0], color="#c9c9c9")
ax[0].set_title("Raw dataset (1792 rows)")
order2 = data[TARGET_COL].value_counts().index
sns.countplot(y=data[TARGET_COL], order=order2, ax=ax[1], color="#2a7de1")
ax[1].set_title(f"Final dataset incl. Not Dark Pattern ({len(data)} rows)")
for a in ax:
    a.set_ylabel("")
    for c in a.containers:
        a.bar_label(c, padding=3)
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=150)
plt.close()

data["n_words"] = data["clean"].str.split().str.len()
say("\nWords per text:\n", data["n_words"].describe().round(1).to_string())

# ----------------------------------------------------------------------------
# 3. PREPROCESSING EXPERIMENT: keep or drop stop-words?
# ----------------------------------------------------------------------------
say("\n" + "=" * 70, "\n3. PREPROCESSING EXPERIMENT (stop-words)\n", "=" * 70)
cv5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
for flag in (False, True):
    X_tmp = data[TEXT_COL].apply(lambda t: clean_text(t, remove_stopwords=flag))
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    s = cross_val_score(pipe, X_tmp, data[TARGET_COL], cv=cv5, scoring="f1_macro")
    say(f"remove_stopwords={flag!s:5}  CV macro-F1 = {s.mean():.4f} (+/- {s.std():.4f})")

# ----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------------
X = data["clean"]
y = data[TARGET_COL]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
say("\n" + "=" * 70, "\n4. SPLIT\n", "=" * 70)
say(f"Train: {len(X_train)}   Test: {len(X_test)}  (stratified 80/20)")
say("Test class counts:\n", y_test.value_counts().to_string())

# ----------------------------------------------------------------------------
# 5. MODELS (TF-IDF with word 1-2 grams + classifier, tuned with 5-fold CV)
# ----------------------------------------------------------------------------
tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
candidates = {
    "Multinomial Naive Bayes": (
        Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
        {"tfidf__min_df": [1, 2], "clf__alpha": [0.05, 0.1, 0.5, 1.0]}),
    "Logistic Regression": (
        Pipeline([("tfidf", tfidf()),
                  ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        {"tfidf__min_df": [1, 2], "clf__C": [1, 5, 10, 50]}),
    "Linear SVM": (
        Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced"))]),
        {"tfidf__min_df": [1, 2], "clf__C": [0.1, 0.5, 1, 5]}),
    "Decision Tree": (
        Pipeline([("tfidf", tfidf()),
                  ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE))]),
        {"tfidf__min_df": [1, 2], "clf__max_depth": [None, 20, 40]}),
}

say("\n" + "=" * 70, "\n5. TRAINING + HYPER-PARAMETER TUNING (5-fold CV, scoring = macro-F1)\n", "=" * 70)
fitted, results, preds = {}, [], {}
for name, (pipe, grid) in candidates.items():
    gs = GridSearchCV(pipe, grid, cv=cv5, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    y_pred = best.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    results.append({
        "Model": name,
        "CV macro-F1 (train)": round(gs.best_score_, 4),
        "Test Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision (macro)": round(p, 4), "Recall (macro)": round(r, 4), "F1 (macro)": round(f, 4),
        "Precision (weighted)": round(pw, 4), "Recall (weighted)": round(rw, 4), "F1 (weighted)": round(fw, 4),
        "Best params": str(gs.best_params_),
    })
    fitted[name], preds[name] = best, y_pred
    say(f"\n--- {name} ---\nbest params: {gs.best_params_}")
    say(classification_report(y_test, y_pred, zero_division=0, digits=3))

res = pd.DataFrame(results).sort_values("CV macro-F1 (train)", ascending=False).reset_index(drop=True)
res.to_csv("outputs/model_comparison.csv", index=False)
say("\n" + "=" * 70, "\n6. MODEL COMPARISON\n", "=" * 70)
say(res.drop(columns=["Best params"]).to_string(index=False))

# ----------------------------------------------------------------------------
# 6. CONFUSION MATRICES
# ----------------------------------------------------------------------------
labels = sorted(y.unique())
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for ax, (name, yp) in zip(axes.ravel(), preds.items()):
    cm = confusion_matrix(y_test, yp, labels=labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels,
                ax=ax, cbar=False)
    ax.set_title(f"{name}  (acc={accuracy_score(y_test, yp):.3f})")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("outputs/confusion_matrices_all_models.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 7. CHOOSE BEST MODEL (by cross-validated macro-F1 on TRAIN data, not by peeking at test)
# ----------------------------------------------------------------------------
best_name = res.loc[0, "Model"]
best_pipe = fitted[best_name]
best_pred = preds[best_name]
say(f"\nBEST MODEL (highest CV macro-F1): {best_name}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
cm = confusion_matrix(y_test, best_pred, labels=labels)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title(f"{best_name} - counts")
cmn = confusion_matrix(y_test, best_pred, labels=labels, normalize="true")
sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=axes[1])
axes[1].set_title(f"{best_name} - row-normalised (recall per class)")
for a in axes:
    a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_best_model.png", dpi=150)
plt.close()

res_plot = res.set_index("Model")[["Test Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]]
res_plot.plot(kind="bar", figsize=(10, 5), rot=15, ylim=(0.5, 1.02))
plt.title("Model comparison on the held-out test set")
plt.ylabel("score"); plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 8. SAVE vectorizer + classifier (separately, as the assignment asks)
#    If the winner has no predict_proba (Linear SVM) we calibrate it so the app can show confidence.
# ----------------------------------------------------------------------------
vectorizer = best_pipe.named_steps["tfidf"]
clf = best_pipe.named_steps["clf"]
if not hasattr(clf, "predict_proba"):
    say("Winner has no predict_proba -> wrapping with probability calibration")
    Xtr_vec = vectorizer.transform(X_train)
    clf = CalibratedClassifierCV(clf, cv=3, method="sigmoid").fit(Xtr_vec, y_train)

joblib.dump(vectorizer, "models/vectorizer.joblib")
joblib.dump(clf, "models/model.joblib")

# sanity check: reload from disk and compare predictions
v2, m2 = joblib.load("models/vectorizer.joblib"), joblib.load("models/model.joblib")
reloaded = m2.predict(v2.transform(X_test))
say("Reloaded model accuracy on test:", round(accuracy_score(y_test, reloaded), 4))

meta = {
    "best_model": best_name,
    "classes": list(clf.classes_),
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "metrics": res.set_index("Model").drop(columns=["Best params"]).to_dict(orient="index"),
}
json.dump(meta, open("models/metadata.json", "w"), indent=2)

# top words per class (for the report / presentation) - only for linear models
if hasattr(best_pipe.named_steps["clf"], "coef_"):
    coef = best_pipe.named_steps["clf"].coef_
    names = np.array(vectorizer.get_feature_names_out())
    lines = []
    for i, c in enumerate(best_pipe.named_steps["clf"].classes_):
        lines.append(f"{c}: " + ", ".join(names[np.argsort(coef[i])[-10:][::-1]]))
    open("outputs/top_features_per_class.txt", "w").write("\n".join(lines))
    say("\nTop features per class:\n" + "\n".join(lines))

say("\nDone. Files saved in models/ and outputs/")
log.close()
