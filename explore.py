from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RESULT_MAP = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}


def parse_time_control(value: object) -> tuple[float, float]:
    """
    Parse common chess time-control formats into:
      - base_seconds
      - increment_seconds

    Examples:
      "600+0"   -> (600, 0)
      "300+5"   -> (300, 5)
      "40/7200" -> (7200, 0)
      "600"     -> (600, 0)

    Unknown / invalid values return (nan, nan).
    """
    if pd.isna(value):
        return np.nan, np.nan

    s = str(value).strip()
    if not s or s == "-":
        return np.nan, np.nan

    # Some datasets use formats like "40/7200:3600"
    # We keep the first segment for base parsing.
    s = s.split(":")[0]

    base = s
    inc = "0"

    if "+" in s:
        base, inc = s.split("+", 1)

    # Formats like "40/7200"
    if "/" in base:
        base = base.split("/")[-1]

    try:
        base_seconds = float(base)
    except ValueError:
        base_seconds = np.nan

    try:
        increment_seconds = float(inc)
    except ValueError:
        increment_seconds = np.nan

    return base_seconds, increment_seconds


def load_and_clean(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    # Keep only valid rows.
    needed = ["Result", "TimeControl", "WhiteElo", "BlackElo", "White", "Black", "ECO", "UTCDate", "UTCTime"]
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df[df["TimeControl"].notna()]
    df = df[df["TimeControl"] != "-"]

    df["Res"] = df["Result"].map(RESULT_MAP)
    df = df.dropna(subset=["Res"])

    # Make numeric columns safe.
    for col in ["WhiteElo", "BlackElo"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["WhiteElo", "BlackElo"])

    # Parse timestamp and sort chronologically.
    df["DT"] = pd.to_datetime(df["UTCDate"].astype(str) + " " + df["UTCTime"].astype(str), errors="coerce")
    df = df.dropna(subset=["DT"])
    df = df.sort_values("DT").reset_index(drop=True)

    # Simple, leakage-free pre-game features.
    df["EloD"] = df["WhiteElo"] - df["BlackElo"]
    df["AvgE"] = (df["WhiteElo"] + df["BlackElo"]) / 2.0

    tc_parsed = df["TimeControl"].apply(parse_time_control)
    df["TCBase"] = tc_parsed.apply(lambda x: x[0])
    df["TCInc"] = tc_parsed.apply(lambda x: x[1])

    df["Year"] = df["DT"].dt.year
    df["Month"] = df["DT"].dt.month
    df["DayOfWeek"] = df["DT"].dt.dayofweek
    df["Hour"] = df["DT"].dt.hour

    # Optional size cap: keep the most recent rows so ordering stays valid.
    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        df = df.tail(max_rows).reset_index(drop=True)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean chess dataset without leakage-prone features.")
    parser.add_argument("--input", default="data/chess_games.csv", help="Path to raw chess CSV")
    parser.add_argument("--output", default="data/ctx.parquet", help="Path to cleaned parquet output")
    parser.add_argument("--max-rows", type=int, default=None, help="Keep only the most recent N rows")
    args = parser.parse_args()

    df = load_and_clean(args.input, max_rows=args.max_rows)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Saved cleaned dataset to: {out}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")


if __name__ == "__main__":
    main()
