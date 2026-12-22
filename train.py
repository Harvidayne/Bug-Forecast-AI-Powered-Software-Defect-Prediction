"""Train a chronological file-level Gradient Boosting baseline."""
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "added", "deleted", "files",
    "max_past_fixes", "sum_past_fixes", "min_author_edits",
]


def load():
    sql = (ROOT / "features.sql").read_text(encoding="utf-8")
    with sqlite3.connect(ROOT / "bugs.db") as db:
        return pd.read_sql_query(sql, db)


def split(df):
    """Chronological 80/20 holdout with a 14-day embargo."""
    df = df.sort_values("ts").reset_index(drop=True)
    cut = df["ts"].quantile(0.8)
    train = df[df.ts < cut - 14 * 24 * 60 * 60]
    test = df[df.ts >= cut]
    if train.empty or test.empty:
        raise ValueError("Not enough chronological data. Mine more history.")
    return train, test


def precision_at_10(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0:
        raise ValueError("Cannot calculate precision@10% on an empty test set.")
    k = max(1, int(np.ceil(len(y) * 0.10)))
    return float(y[np.argsort(-scores)[:k]].mean())


def main():
    data = load()
    print(f"Loaded {len(data)} file-change examples.")
    print(f"Bug-label rate: {data.buggy.mean():.3f}")

    if len(data) < 30 or data.buggy.nunique() < 2:
        raise SystemExit(
            "Need at least 30 examples and both label classes. "
            "Mine more repositories or inspect the label heuristic."
        )

    train, test = split(data)
    if train.buggy.nunique() < 2:
        raise SystemExit("Training period contains only one class; collect more data.")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, random_state=42
        )),
    ])
    model.fit(train[FEATURES], train.buggy)
    scores = model.predict_proba(test[FEATURES])[:, 1]

    print(f"Train examples: {len(train)} | Test examples: {len(test)}")
    print(f"Precision@10%: {precision_at_10(test.buggy, scores):.3f}")
    print(f"Random-ranking reference: {test.buggy.mean():.3f}")

    joblib.dump(model, ROOT / "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
