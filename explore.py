from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd


USECOLS = [
    "White",
    "Black",
    "Result",
    "UTCDate",
    "UTCTime",
    "WhiteElo",
    "BlackElo",
    "ECO",
    "Opening",
    "TimeControl",
]

RESULT_MAP = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}


def parse_time_control(tc: object) -> tuple[float, float, str]:
    if pd.isna(tc):
        return np.nan, np.nan, "unknown"

    s = str(tc).strip()
    if not s or s == "-":
        return np.nan, np.nan, "unknown"

    s = s.split(":")[0]
    base = s
    inc = "0"

    if "+" in s:
        base, inc = s.split("+", 1)

    if "/" in base:
        base = base.split("/")[-1]

    try:
        base_sec = float(base)
    except ValueError:
        base_sec = np.nan

    try:
        inc_sec = float(inc)
    except ValueError:
        inc_sec = np.nan

    if pd.isna(base_sec):
        bucket = "unknown"
    elif base_sec <= 180:
        bucket = "bullet"
    elif base_sec <= 600:
        bucket = "blitz"
    elif base_sec <= 1800:
        bucket = "rapid"
    else:
        bucket = "classical"

    return base_sec, inc_sec, bucket


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=USECOLS, low_memory=False)

    df["ECO"] = df["ECO"].fillna("Unknown").astype(str)
    df["Opening"] = df["Opening"].fillna("Unknown").astype(str)
    df["TimeControl"] = df["TimeControl"].fillna("Unknown").astype(str)

    df = df[df["TimeControl"].notna() & (df["TimeControl"] != "-")].copy()

    df["Res"] = df["Result"].map(RESULT_MAP)
    df = df.dropna(subset=["Res"]).copy()

    df["WhiteElo"] = pd.to_numeric(df["WhiteElo"], errors="coerce")
    df["BlackElo"] = pd.to_numeric(df["BlackElo"], errors="coerce")
    df = df.dropna(subset=["WhiteElo", "BlackElo"]).copy()

    df["DT"] = pd.to_datetime(
        df["UTCDate"].astype(str) + " " + df["UTCTime"].astype(str),
        errors="coerce",
    )
    df = df.dropna(subset=["DT"]).copy()

    all_p = pd.concat([df["White"], df["Black"]])
    valid = all_p.value_counts()[all_p.value_counts() >= 7].index
    df = df[
        df["White"].isin(valid) &
        df["Black"].isin(valid)
    ]

    return df.sort_values("DT").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fair White's first-move advantage a bit.
    df["WhiteAdjElo"] = df["WhiteElo"] + 35.0
    df["EloD"] = df["WhiteAdjElo"] - df["BlackElo"]
    df["AvgE"] = (df["WhiteAdjElo"] + df["BlackElo"]) / 2.0

    parsed = df["TimeControl"].apply(parse_time_control)
    df["BaseSec"] = parsed.apply(lambda x: x[0]).astype("float32")
    df["IncSec"] = parsed.apply(lambda x: x[1]).astype("float32")
    df["TimeBucket"] = parsed.apply(lambda x: x[2]).astype("string")

    # Global ECO rate from past rows only.
    df["_white_win"] = (df["Res"] == 2).astype(np.int8)
    eco_grp = df.groupby("ECO", sort=False)
    eco_wins_before = eco_grp["_white_win"].cumsum() - df["_white_win"]
    eco_games_before = eco_grp.cumcount()
    df["EcoGlobalRate"] = ((eco_wins_before + 1.0) / (eco_games_before + 2.0)).astype("float32")

    # Last-12 ECO mastery for White and Black, past-only.
    white_score = df["Res"].map({2: 1.0, 1: 0.5, 0: 0.0}).astype("float32")
    black_score = 1.0 - white_score

    w_hist: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=12))
    b_hist: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=12))

    w_rates, b_rates = [], []

    for row, ws, bs in zip(df.itertuples(index=False), white_score.tolist(), black_score.tolist()):
        wk = (row.White, row.ECO)
        bk = (row.Black, row.ECO)

        wq = w_hist[wk]
        bq = b_hist[bk]

        w_rate = (sum(wq) + 1.0) / (len(wq) + 2.0) if len(wq) else 0.5
        b_rate = (sum(bq) + 1.0) / (len(bq) + 2.0) if len(bq) else 0.5

        w_rates.append(w_rate)
        b_rates.append(b_rate)

        wq.append(float(ws))
        bq.append(float(bs))

    df["W_ECO12"] = pd.Series(w_rates, index=df.index).astype("float32")
    df["B_ECO12"] = pd.Series(b_rates, index=df.index).astype("float32")
    df["MGap"] = (df["W_ECO12"] - df["B_ECO12"]).astype("float32")

    out_cols = [
        "DT",
        "WhiteElo",
        "BlackElo",
        "WhiteAdjElo",
        "EloD",
        "AvgE",
        "TimeControl",
        "TimeBucket",
        "BaseSec",
        "IncSec",
        "ECO",
        "Opening",
        "EcoGlobalRate",
        "W_ECO12",
        "B_ECO12",
        "MGap",
        "Res",
    ]
    return df[out_cols].copy()


df = load_raw("data/chess_games.csv")
df = build_features(df)

df.to_csv("data/clean_games.csv", index=False)

print("Saved: data/clean_games.csv")
print(f"Rows: {len(df):,}")
print(df["Res"].value_counts().sort_index())