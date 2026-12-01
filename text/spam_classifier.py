"""
Text Classification (SMS spam vs ham)
Models : Logistic Regression and Linear SVM
Steps  : text cleaning -> TF-IDF -> tune 1 hyperparameter per model on the
         VALIDATION set -> evaluate once on the unseen TEST set.
Usage  : python spam_classifier.py [path/to/sms-spam-collection.csv]
"""
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
SEED = 42
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "sms-spam-collection.csv"
MAX_FEATURES = 5000          # vocabulary size cap for TF-IDF
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]   # hyperparameter grid

# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)[["label", "message"]].dropna()
n_raw = len(df)
df = df.drop_duplicates().reset_index(drop=True)   # avoid train/test leakage
print(f"Rows: {n_raw} -> {len(df)} after removing exact duplicates")
print(df["label"].value_counts().to_string(), "\n")

# ----------------------------------------------------------------------------
# 2. Text cleaning: lowercase, strip HTML, punctuation, numbers, stopwords
# ----------------------------------------------------------------------------
HTML_RE = re.compile(r"<[^>]+>")
NON_LETTER_RE = re.compile(r"[^a-z\s]")   # removes punctuation AND digits
STOP = set(ENGLISH_STOP_WORDS)


def clean_text(text: str) -> str:
    text = text.lower()
    text = HTML_RE.sub(" ", text)
    text = NON_LETTER_RE.sub(" ", text)
    return " ".join(w for w in text.split() if w not in STOP)


df["clean"] = df["message"].apply(clean_text)
y = (df["label"] == "spam").astype(int).values          # spam = 1
class_names = ["ham", "spam"]

# ----------------------------------------------------------------------------
# 3. Train / validation / test split  (70 / 15 / 15, stratified)
# ----------------------------------------------------------------------------
X_tr, X_tmp, y_tr, y_tmp = train_test_split(
    df["clean"], y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"Train {len(X_tr)} | Validation {len(X_val)} | Test {len(X_te)}\n")

# ----------------------------------------------------------------------------
# 4. Feature extraction: TF-IDF (fit on TRAIN only)
# ----------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 1))
Xtr = tfidf.fit_transform(X_tr)
Xval = tfidf.transform(X_val)
Xte = tfidf.transform(X_te)
vocab_size = len(tfidf.vocabulary_)
print(f"TF-IDF vocabulary size used: {vocab_size} "
      f"(max_features={MAX_FEATURES}, unigrams)\n")

# ----------------------------------------------------------------------------
# 5. Hyperparameter tuning on the VALIDATION set (C for both models)
#    Selection metric: F1 of the spam class (data is imbalanced).
# ----------------------------------------------------------------------------
def make_model(name, C):
    if name == "Logistic Regression":
        return LogisticRegression(C=C, class_weight="balanced",
                                  max_iter=2000, random_state=SEED)
    return LinearSVC(C=C, class_weight="balanced", max_iter=10000,
                     random_state=SEED)


models = ["Logistic Regression", "Linear SVM"]
val_curves, best = {}, {}
for name in models:
    scores = []
    for C in C_GRID:
        m = make_model(name, C).fit(Xtr, y_tr)
        scores.append(f1_score(y_val, m.predict(Xval), pos_label=1))
    val_curves[name] = scores
    best_C = C_GRID[int(np.argmax(scores))]      # first best (smaller C) on ties
    best[name] = {"C": best_C, "val_f1": max(scores)}
    print(f"{name}: validation spam-F1 per C")
    for C, s in zip(C_GRID, scores):
        print(f"   C={C:<6} F1={s:.4f}{'  <-- best' if C == best_C else ''}")
    print()

# ----------------------------------------------------------------------------
# 6. Final evaluation on the UNSEEN test set
# ----------------------------------------------------------------------------
results, cms = {}, {}
for name in models:
    model = make_model(name, best[name]["C"]).fit(Xtr, y_tr)
    pred = model.predict(Xte)
    results[name] = {
        "accuracy": accuracy_score(y_te, pred),
        "report": classification_report(y_te, pred, target_names=class_names,
                                        output_dict=True, digits=4),
    }
    cms[name] = confusion_matrix(y_te, pred)
    print("=" * 62)
    print(f"{name}  (best C = {best[name]['C']}, vocab = {vocab_size})")
    print("=" * 62)
    print(f"Test accuracy: {results[name]['accuracy']:.4f}\n")
    print("Confusion matrix (rows = true, cols = predicted)")
    print(pd.DataFrame(cms[name], index=[f"true {c}" for c in class_names],
                       columns=[f"pred {c}" for c in class_names]).to_string())
    print("\n" + classification_report(y_te, pred, target_names=class_names,
                                      digits=4))

# ----------------------------------------------------------------------------
# 7. Visual summary
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
for name, s in val_curves.items():
    ax.plot(C_GRID, s, marker="o", label=name)
    ax.scatter([best[name]["C"]], [best[name]["val_f1"]], s=140,
               facecolors="none", edgecolors="red", linewidths=2)
ax.set_xscale("log")
ax.set_xlabel("C (inverse regularisation strength)")
ax.set_ylabel("Validation F1 (spam)")
ax.set_title("Hyperparameter tuning on validation set")
ax.grid(alpha=.3)
ax.legend()

for ax, name in zip([axes[0, 1], axes[1, 0]], models):
    cm = cms[name]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], [f"pred {c}" for c in class_names])
    ax.set_yticks([0, 1], [f"true {c}" for c in class_names])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"{name}\nTest accuracy {results[name]['accuracy']:.4f}")

ax = axes[1, 1]
labels = ["Precision", "Recall", "F1"]
keys = ["precision", "recall", "f1-score"]
x = np.arange(len(labels))
w = 0.2
k = 0
for name in models:
    for cls in class_names:
        vals = [results[name]["report"][cls][key] for key in keys]
        ax.bar(x + (k - 1.5) * w, vals, w, label=f"{name} - {cls}")
        k += 1
ax.set_xticks(x, labels)
ax.set_ylim(0.8, 1.01)
ax.set_title("Per-class test metrics")
ax.legend(fontsize=8, loc="lower left")
ax.grid(axis="y", alpha=.3)

plt.suptitle(f"SMS spam classification  |  TF-IDF vocabulary = {vocab_size}",
             fontsize=14)
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("Saved results.png")
