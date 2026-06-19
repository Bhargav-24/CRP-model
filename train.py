from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "WhiteElo",
    "BlackElo",
    "EloD",
    "AvgE",
    "TCBase",
    "TCInc",
    "Year",
    "Month",
    "DayOfWeek",
    "Hour",
]

CATEGORICAL_FEATURES = [
    "ECO",
]


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a leakage-safe chess outcome model.")
    parser.add_argument("--input", default="data/ctx.parquet", help="Path to cleaned parquet")
    parser.add_argument("--model-out", default="model.pkl", help="Where to save the trained pipeline")
    parser.add_argument("--cv-splits", type=int, default=5, help="Number of time-series CV splits")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_parquet(path)

    needed = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["Res", "DT"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in cleaned dataset: {missing}")

    # Make sure rows are ordered in time.
    df = df.sort_values("DT").reset_index(drop=True)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Res"].astype(int)

    pipe = build_pipeline(random_state=args.random_state)

    tscv = TimeSeriesSplit(n_splits=args.cv_splits)
    print("Running time-series cross-validation...")
    cv_scores = cross_val_score(pipe, X, y, cv=tscv, scoring="accuracy", n_jobs=None)

    print(f"CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print(f"Fold scores: {', '.join(f'{s:.4f}' for s in cv_scores)}")

    print("Fitting final model on all available data...")
    pipe.fit(X, y)

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out)

    print(f"Saved trained pipeline to: {out}")


if __name__ == "__main__":
    main()
