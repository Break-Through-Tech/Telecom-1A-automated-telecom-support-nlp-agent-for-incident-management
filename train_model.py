"""Fit the final model and save it to models/ (November Task #2).

Uses the same setup that won the October comparison: TF-IDF on unigrams and
bigrams plus Logistic Regression with balanced class weights from the training
split only. Only train.csv is used for fitting. Validation is reported as a
check that the saved model reproduces the notebook result. The test set is not
touched here; evaluate.py handles it.

Run:  python train_model.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def get_class_weights(labels):
    classes = np.array(sorted(labels.unique()))
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    weights_dict = {}
    for label, weight in zip(classes, weights):
        weights_dict[str(label)] = float(weight)
    return weights_dict


def main():
    df_train = pd.read_csv(ROOT / "train.csv")
    df_val = pd.read_csv(ROOT / "validation.csv")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(df_train["text_clean"])
    X_val = vectorizer.transform(df_val["text_clean"])

    weights = get_class_weights(df_train["label"])
    model = LogisticRegression(max_iter=1000, class_weight=weights, random_state=42)
    model.fit(X_train, df_train["label"])

    val_pred = model.predict(X_val)
    val_accuracy = accuracy_score(df_val["label"], val_pred)
    val_macro_f1 = f1_score(df_val["label"], val_pred, average="macro")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    joblib.dump(model, MODEL_DIR / "classifier.joblib")

    metadata = {
        "model": "LogisticRegression (balanced class weights)",
        "vectorizer": "TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)",
        "trained_on": "train.csv",
        "train_rows": int(len(df_train)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "classes": list(model.classes_),
        "class_weights": weights,
        "validation_accuracy": round(float(val_accuracy), 4),
        "validation_macro_f1": round(float(val_macro_f1), 4),
        "sklearn_version": sklearn.__version__,
    }
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to {MODEL_DIR}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation macro F1: {val_macro_f1:.4f}")


if __name__ == "__main__":
    main()
