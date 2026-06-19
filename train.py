from __future__ import annotations

import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TIME_COL = "DT"
TARGET = "Res"

NUM_FEATURES = [
    "WhiteElo",
    "BlackElo",
    "WhiteAdjElo",
    "EloD",
    "AvgE",
    "BaseSec",
    "IncSec",
    "EcoGlobalRate",
    "W_ECO12",
    "B_ECO12",
    "MGap",
]

CAT_FEATURES = ["TimeBucket", "ECO", "Opening"]


def split_chrono(df: pd.DataFrame, train_frac: float = 0.70, valid_frac: float = 0.15):
    n = len(df)
    train_end = int(n * train_frac)
    valid_end = int(n * (train_frac + valid_frac))

    if train_end <= 0 or valid_end <= train_end or valid_end >= n:
        raise ValueError("Bad split fractions")

    return df.iloc[:train_end].copy(), df.iloc[train_end:valid_end].copy(), df.iloc[valid_end:].copy()


df = pd.read_csv("data/clean_games.csv", low_memory=False)

df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)

required = set(NUM_FEATURES + CAT_FEATURES + [TARGET])
missing = sorted(required - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

train_df, valid_df, test_df = split_chrono(df, 0.70, 0.15)

X_train = train_df[NUM_FEATURES + CAT_FEATURES]
y_train = train_df[TARGET].astype(int)

X_valid = valid_df[NUM_FEATURES + CAT_FEATURES]
y_valid = valid_df[TARGET].astype(int)

X_test = test_df[NUM_FEATURES + CAT_FEATURES]
y_test = test_df[TARGET].astype(int)

preprocess = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            CAT_FEATURES
        ),
    ]
)

X_train_t = preprocess.fit_transform(X_train)
X_valid_t = preprocess.transform(X_valid)
X_test_t = preprocess.transform(X_test)

model = lgb.LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=25,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.85,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

print(f"Train rows: {len(train_df):,}")
print(f"Valid rows: {len(valid_df):,}")
print(f"Test rows : {len(test_df):,}")
print("Training LightGBM...")

model.fit(
    X_train_t,
    y_train,
    eval_set=[(X_valid_t, y_valid)],
    eval_metric="multi_logloss",
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(period=100)
    ]
)

valid_pred = model.predict(X_valid_t)
test_pred = model.predict(X_test_t)
test_proba = model.predict_proba(X_test_t)

print(f"\nValidation accuracy: {accuracy_score(y_valid, valid_pred):.4f}")
print(f"Test accuracy      : {accuracy_score(y_test, test_pred):.4f}")
print(f"Test logloss       : {log_loss(y_test, test_proba, labels=model.classes_):.4f}")

print("\nClass order:", list(model.classes_))
print("\nClassification report on test:")
print(classification_report(y_test, test_pred, digits=4))

joblib.dump(
    {
        "preprocess": preprocess,
        "model": model,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "classes_": model.classes_,
    },
    "model.pkl"
)

print("\nSaved model bundle to: model.pkl")