"""Train saved estimators for the Streamlit app. Run from any folder."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
SEED = 42


def clean_numeric_data(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    engine = frame["Engine Size (L)"].astype(str)
    frame["Engine Type"] = np.where(
        engine.str.contains("hybrid", case=False, na=False), 2,
        np.where(engine.str.contains("electric", case=False, na=False), 1, 0),
    )
    for col in ["Engine Size (L)", "Horsepower", "Torque (lb-ft)", "0-60 MPH Time (seconds)"]:
        frame[col] = pd.to_numeric(frame[col].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    frame.loc[frame["Engine Type"] == 1, "Engine Size (L)"] = 0
    frame["Price (in USD)"] = pd.to_numeric(
        frame["Price (in USD)"].astype(str).str.replace(r'[$,"]', "", regex=True).str.strip(), errors="coerce"
    )
    frame = frame.dropna(subset=["Price (in USD)"]).drop_duplicates().copy()
    for col in ["Engine Size (L)", "Horsepower", "Torque (lb-ft)", "0-60 MPH Time (seconds)"]:
        frame[col] = frame[col].fillna(frame[col].median())
    return frame


def make_car_features(frame: pd.DataFrame, columns=None) -> pd.DataFrame:
    # During training, drop one category per field to match the notebook.
    # At inference, keep all row-level dummy columns before reindexing to the
    # saved training schema; drop_first=True on a single row would drop its
    # only make and model and encode the car as the baseline categories.
    cats = pd.get_dummies(
        frame[["Car Make", "Car Model"]], drop_first=columns is None, dtype=float
    )
    nums = frame[["Year", "Engine Size (L)", "Horsepower", "Torque (lb-ft)", "0-60 MPH Time (seconds)", "Engine Type"]].astype(float)
    result = pd.concat([cats, nums], axis=1)
    return result if columns is None else result.reindex(columns=columns, fill_value=0)


def train_numpy_linear_regression(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> np.ndarray:
    """Fit linear regression weights with batch gradient descent."""
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    weights = np.zeros((X.shape[1], 1), dtype=float)
    for _ in range(iterations):
        errors = X @ weights - y
        gradients = (2 / X.shape[0]) * (X.T @ errors)
        weights -= learning_rate * gradients
    return weights


def train_numerical():
    data = clean_numeric_data(pd.read_csv(ROOT / "numerical" / "Sport car price.csv"))
    X = make_car_features(data)
    y = data["Price (in USD)"].astype(float)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.30, random_state=SEED)
    tuning_scaler = StandardScaler().fit(X_train)
    train_scaled = tuning_scaler.transform(X_train)
    val_scaled = tuning_scaler.transform(X_val)
    best_k, best_rmse = 1, float("inf")
    for k in range(1, min(500, len(X_train)) + 1):
        candidate = KNeighborsRegressor(n_neighbors=k).fit(train_scaled, y_train)
        rmse = mean_squared_error(y_val, candidate.predict(val_scaled)) ** 0.5
        if rmse < best_rmse:
            best_k, best_rmse = k, rmse
    columns = X.columns.tolist()
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    X_numpy = np.column_stack((np.ones(X_scaled.shape[0]), X_scaled))
    numpy_learning_rate = 0.000195
    numpy_iterations = 10000
    numpy_weights = train_numpy_linear_regression(
        X_numpy, y.to_numpy(), numpy_learning_rate, numpy_iterations
    )
    joblib.dump({
        "feature_names": columns,
        "makes": sorted(data["Car Make"].unique().tolist()),
        "models": sorted(data["Car Model"].unique().tolist()),
        "medians": {c: float(data[c].median()) for c in ["Engine Size (L)", "Horsepower", "Torque (lb-ft)", "0-60 MPH Time (seconds)"]},
        "scaler": scaler,
        "linear_regression": LinearRegression().fit(X_scaled, y),
        "numpy_weights": numpy_weights,
        "numpy_learning_rate": numpy_learning_rate,
        "numpy_iterations": numpy_iterations,
        "knn_regressor": KNeighborsRegressor(n_neighbors=best_k).fit(X_scaled, y),
        "knn_k": best_k,
        "validation_rmse": float(best_rmse),
    }, MODEL_DIR / "numerical.joblib")
    print(
        f"Saved numerical models (KNN k={best_k}, validation RMSE={best_rmse:,.2f}; "
        f"NumPy learning rate={numpy_learning_rate}, iterations={numpy_iterations})."
    )


def color_histogram(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.uint8)
    features = []
    for channel in range(3):
        hist = cv2.calcHist([array], [channel], None, [32], [0, 256])
        features.extend(cv2.normalize(hist, hist).flatten())
    return np.asarray(features, dtype=np.float32)


def train_images():
    dataset = ROOT / "images" / "flowers"
    X, y = [], []
    for class_dir in sorted(p for p in dataset.iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                with Image.open(path) as image:
                    X.append(color_histogram(image))
                    y.append(class_dir.name)
            except Exception as exc:
                print(f"Skipping {path.name}: {exc}")
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    joblib.dump({
        "scaler": scaler,
        "logistic_regression": LogisticRegression(max_iter=2000, C=0.1, random_state=SEED).fit(X_scaled, y),
        "knn_classifier": KNeighborsClassifier(n_neighbors=21, weights="distance").fit(X_scaled, y),
        "classes": sorted(np.unique(y).tolist()),
    }, MODEL_DIR / "images.joblib")
    print(f"Saved image models ({len(y)} images, {len(np.unique(y))} classes).")


HTML_RE = re.compile(r"<[^>]+>")
NON_LETTER_RE = re.compile(r"[^a-z\s]")
STOP = set(ENGLISH_STOP_WORDS)


def clean_text(text: str) -> str:
    text = HTML_RE.sub(" ", str(text).lower())
    text = NON_LETTER_RE.sub(" ", text)
    return " ".join(word for word in text.split() if word not in STOP)


def train_text():
    data = pd.read_csv(ROOT / "text" / "sms-spam-collection.csv")[["label", "message"]].dropna()
    data = data.drop_duplicates().reset_index(drop=True)
    y = (data["label"] == "spam").astype(int).to_numpy()
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 1))
    X = vectorizer.fit_transform(data["message"].map(clean_text))
    joblib.dump({
        "vectorizer": vectorizer,
        "logistic_regression": LogisticRegression(C=30, class_weight="balanced", max_iter=2000, random_state=SEED).fit(X, y),
        "linear_svm": LinearSVC(C=10, class_weight="balanced", max_iter=10000, random_state=SEED).fit(X, y),
    }, MODEL_DIR / "text.joblib")
    print(f"Saved text models ({len(data)} messages, vocabulary={len(vectorizer.vocabulary_)}).")


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    train_numerical()
    train_images()
    train_text()
    print(f"Saved all model artifacts in {MODEL_DIR}")


if __name__ == "__main__":
    main()
