"""Session 2 — Data Cleaning & Manipulation with NumPy and Pandas.

Loads the real-world Titanic dataset (``titanic.csv``) into a Pandas DataFrame,
inspects its structure, cleans missing values, duplicates, and data types,
performs filtering, sorting, grouping, and aggregation, benchmarks a NumPy
vectorised calculation against an equivalent pure Python loop, and saves both
the cleaned CSV and a structured JSON summary report.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_INPUT_CSV = Path("titanic.csv")
DEFAULT_CLEANED_CSV = Path("titanic_cleaned.csv")
DEFAULT_SUMMARY_JSON = Path("analysis_summary.json")


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the Titanic CSV dataset into a Pandas DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    return pd.read_csv(csv_path)


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural metadata, dtypes, missing counts, and duplicate count."""
    missing_counts = {col: int(count) for col, count in df.isna().sum().items()}
    missing_pct = {
        col: round((count / len(df)) * 100, 2) if len(df) > 0 else 0.0
        for col, count in missing_counts.items()
    }
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "total_missing_cells": int(sum(missing_counts.values())),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
    }


def clean_titanic_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean missing values, duplicates, and incorrect data types.

    Returns the cleaned DataFrame and a log describing the transformations applied.
    """
    df = raw_df.copy()
    before_rows = len(df)
    missing_before = {col: int(v) for col, v in df.isna().sum().items() if v > 0}

    # 1. Remove exact duplicate rows
    exact_duplicates = int(df.duplicated().sum())
    if exact_duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    after_dedup_rows = len(df)

    # Check near-duplicates on core identity columns (reported, not blindly dropped)
    key_cols = [c for c in ("Name", "Sex", "Age", "Ticket") if c in df.columns]
    near_duplicates = int(df.duplicated(subset=key_cols).sum()) if key_cols else 0

    # 2. Trim whitespace and coerce numeric columns before imputation
    for text_col in ("Name", "Ticket", "Cabin", "Sex", "Embarked"):
        if text_col in df.columns:
            df[text_col] = df[text_col].astype("string").str.strip()

    for num_col in ("PassengerId", "Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # 3. Handle missing values
    #    - Age: group median by (Pclass, Sex), falling back to global median
    age_missing_filled = int(df["Age"].isna().sum())
    if age_missing_filled > 0:
        group_medians = df.groupby(["Pclass", "Sex"], dropna=False)["Age"].transform("median")
        global_age_median = float(df["Age"].median())
        df["Age"] = df["Age"].fillna(group_medians).fillna(global_age_median)

    #    - Fare: group median by Pclass, falling back to global median
    fare_missing_filled = int(df["Fare"].isna().sum())
    if fare_missing_filled > 0:
        fare_group_medians = df.groupby("Pclass", dropna=False)["Fare"].transform("median")
        global_fare_median = float(df["Fare"].median())
        df["Fare"] = df["Fare"].fillna(fare_group_medians).fillna(global_fare_median)

    #    - Embarked: mode (most frequent embarkation port)
    embarked_missing_filled = int(df["Embarked"].isna().sum())
    embarked_mode = str(df["Embarked"].mode().iloc[0]) if not df["Embarked"].mode().empty else "S"
    if embarked_missing_filled > 0:
        df["Embarked"] = df["Embarked"].fillna(embarked_mode)

    #    - Cabin: create binary indicator + deck feature, fill missing with "Unknown"
    cabin_missing_filled = int(df["Cabin"].isna().sum())
    df["HasCabin"] = df["Cabin"].notna()
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")
    df["Cabin"] = df["Cabin"].fillna("Unknown")

    # 4. Feature engineering for richer analysis
    df["FamilySize"] = (df["SibSp"] + df["Parch"] + 1).astype("int32")
    df["IsAlone"] = (df["FamilySize"] == 1)
    df["FarePerPerson"] = np.round(df["Fare"] / df["FamilySize"], 4)
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 12, 18, 35, 60, 120],
        labels=["Child", "Teen", "Young Adult", "Adult", "Senior"],
        include_lowest=True,
    )
    df["SurvivedLabel"] = df["Survived"].map({0: "No", 1: "Yes"})

    # 5. Fix data types explicitly
    df["PassengerId"] = df["PassengerId"].astype("int32")
    df["Survived"] = df["Survived"].astype("int8")
    df["Pclass"] = pd.Categorical(df["Pclass"].astype("int8"), categories=[1, 2, 3], ordered=True)
    df["SibSp"] = df["SibSp"].astype("int32")
    df["Parch"] = df["Parch"].astype("int32")
    df["Age"] = df["Age"].astype("float64")
    df["Fare"] = df["Fare"].astype("float64")
    df["Sex"] = df["Sex"].astype("category")
    df["Embarked"] = df["Embarked"].astype("category")
    df["Deck"] = df["Deck"].astype("category")
    df["SurvivedLabel"] = df["SurvivedLabel"].astype("category")
    df["HasCabin"] = df["HasCabin"].astype("bool")
    df["IsAlone"] = df["IsAlone"].astype("bool")

    cleaning_log = {
        "rows_before": before_rows,
        "rows_after": after_dedup_rows,
        "exact_duplicates_removed": exact_duplicates,
        "near_duplicates_detected": near_duplicates,
        "missing_before": missing_before,
        "missing_after_total": int(df.isna().sum().sum()),
        "imputations": {
            "Age": {"count": age_missing_filled, "strategy": "median by (Pclass, Sex)"},
            "Fare": {"count": fare_missing_filled, "strategy": "median by Pclass"},
            "Embarked": {"count": embarked_missing_filled, "strategy": f"mode ({embarked_mode})"},
            "Cabin": {"count": cabin_missing_filled, "strategy": "filled with 'Unknown' + extracted Deck & HasCabin"},
        },
    }
    return df, cleaning_log


def filter_sort_group_aggregate(df: pd.DataFrame) -> dict[str, Any]:
    """Demonstrate filtering, sorting, grouping, and aggregation on cleaned data."""
    # Filtering
    first_class_female_survivors = df[
        (df["Pclass"] == 1) & (df["Sex"] == "female") & (df["Survived"] == 1)
    ]
    children = df[df["Age"] < 18]
    high_fare_passengers = df[df["Fare"] >= 100.0]

    # Sorting
    top_10_fares = (
        df.sort_values(by=["Fare", "Age"], ascending=[False, True])[
            ["PassengerId", "Name", "Pclass", "Sex", "Age", "Fare", "SurvivedLabel"]
        ]
        .head(10)
        .to_dict(orient="records")
    )
    for rec in top_10_fares:
        rec["Pclass"] = int(rec["Pclass"])
        rec["Fare"] = round(float(rec["Fare"]), 2)
        rec["Age"] = round(float(rec["Age"]), 2)

    # Grouping & Aggregation — by Pclass & Sex
    by_class_sex_df = (
        df.groupby(["Pclass", "Sex"], observed=True)
        .agg(
            passengers=("PassengerId", "count"),
            survivors=("Survived", "sum"),
            survival_rate_pct=("Survived", lambda s: round(float(s.mean()) * 100, 2)),
            avg_age=("Age", lambda s: round(float(s.mean()), 2)),
            median_fare=("Fare", lambda s: round(float(s.median()), 2)),
        )
        .reset_index()
    )
    by_class_sex = []
    for row in by_class_sex_df.to_dict(orient="records"):
        row["Pclass"] = int(row["Pclass"])
        row["passengers"] = int(row["passengers"])
        row["survivors"] = int(row["survivors"])
        by_class_sex.append(row)

    # Grouping & Aggregation — by Embarked
    by_embarked_df = (
        df.groupby("Embarked", observed=True)
        .agg(
            passengers=("PassengerId", "count"),
            survivors=("Survived", "sum"),
            survival_rate_pct=("Survived", lambda s: round(float(s.mean()) * 100, 2)),
            avg_fare=("Fare", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
        .sort_values(by="survival_rate_pct", ascending=False)
    )
    by_embarked = by_embarked_df.to_dict(orient="records")

    # Grouping & Aggregation — by AgeGroup
    by_age_group_df = (
        df.groupby("AgeGroup", observed=True)
        .agg(
            passengers=("PassengerId", "count"),
            survivors=("Survived", "sum"),
            survival_rate_pct=("Survived", lambda s: round(float(s.mean()) * 100, 2)),
            avg_fare=("Fare", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )
    by_age_group = [
        {**row, "AgeGroup": str(row["AgeGroup"])}
        for row in by_age_group_df.to_dict(orient="records")
    ]

    # Grouping & Aggregation — by HasCabin
    by_cabin_df = (
        df.groupby("HasCabin", observed=True)
        .agg(
            passengers=("PassengerId", "count"),
            survival_rate_pct=("Survived", lambda s: round(float(s.mean()) * 100, 2)),
            avg_fare=("Fare", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
    )
    by_cabin = [
        {**row, "HasCabin": bool(row["HasCabin"])}
        for row in by_cabin_df.to_dict(orient="records")
    ]

    return {
        "overall_survival_rate_pct": round(float(df["Survived"].mean()) * 100, 2),
        "filters": {
            "first_class_female_survivors_count": int(len(first_class_female_survivors)),
            "children_under_18_count": int(len(children)),
            "children_survival_rate_pct": round(float(children["Survived"].mean()) * 100, 2)
            if len(children) > 0
            else 0.0,
            "high_fare_100_plus_count": int(len(high_fare_passengers)),
        },
        "top_10_fares": top_10_fares,
        "grouped_by_class_and_sex": by_class_sex,
        "grouped_by_embarked": by_embarked,
        "grouped_by_age_group": by_age_group,
        "grouped_by_has_cabin": by_cabin,
    }


def _python_loop_metric(
    fares: list[float],
    ages: list[float],
    family_sizes: list[int],
) -> list[float]:
    """Compute sqrt(fare^2 + age^2) / family_size using a pure Python loop."""
    output: list[float] = []
    for fare, age, fam in zip(fares, ages, family_sizes):
        output.append(math.sqrt(fare * fare + age * age) / fam)
    return output


def _numpy_vectorised_metric(
    fares: np.ndarray,
    ages: np.ndarray,
    family_sizes: np.ndarray,
) -> np.ndarray:
    """Compute sqrt(fare^2 + age^2) / family_size using NumPy vectorisation."""
    return np.sqrt(fares * fares + ages * ages) / family_sizes


def benchmark_numpy_vs_loop(
    df: pd.DataFrame,
    repeat_factor: int = 500,
) -> dict[str, Any]:
    """Compare pure Python loop vs NumPy vectorised computation speed and accuracy."""
    fares_arr = df["Fare"].to_numpy(dtype=np.float64)
    ages_arr = df["Age"].to_numpy(dtype=np.float64)
    fam_arr = df["FamilySize"].to_numpy(dtype=np.float64)

    # 1. Run on actual dataset size to verify exact values
    loop_dataset = _python_loop_metric(
        fares_arr.tolist(), ages_arr.tolist(), fam_arr.astype(int).tolist()
    )
    vec_dataset = _numpy_vectorised_metric(fares_arr, ages_arr, fam_arr)
    dataset_max_diff = float(np.max(np.abs(np.array(loop_dataset) - vec_dataset)))

    # 2. Scale up by repeating the real rows for a stable, measurable benchmark
    big_fares_arr = np.tile(fares_arr, repeat_factor)
    big_ages_arr = np.tile(ages_arr, repeat_factor)
    big_fam_arr = np.tile(fam_arr, repeat_factor)

    big_fares_list = big_fares_arr.tolist()
    big_ages_list = big_ages_arr.tolist()
    big_fam_list = big_fam_arr.astype(int).tolist()

    t0 = time.perf_counter()
    loop_big = _python_loop_metric(big_fares_list, big_ages_list, big_fam_list)
    loop_ms = (time.perf_counter() - t0) * 1000

    # Warm-up NumPy once before timing
    _ = _numpy_vectorised_metric(big_fares_arr, big_ages_arr, big_fam_arr)
    t1 = time.perf_counter()
    vec_big = _numpy_vectorised_metric(big_fares_arr, big_ages_arr, big_fam_arr)
    vec_ms = (time.perf_counter() - t1) * 1000

    speedup = round(loop_ms / vec_ms, 2) if vec_ms > 0 else float("inf")
    results_match = bool(np.allclose(loop_big, vec_big, rtol=1e-12, atol=1e-12))

    return {
        "formula": "sqrt(Fare^2 + Age^2) / FamilySize",
        "dataset_elements": int(len(fares_arr)),
        "dataset_mean_value": round(float(np.mean(vec_dataset)), 4),
        "dataset_max_abs_diff": dataset_max_diff,
        "benchmark_elements": int(len(big_fares_arr)),
        "repeat_factor": int(repeat_factor),
        "python_loop_ms": round(loop_ms, 3),
        "numpy_vectorised_ms": round(vec_ms, 3),
        "speedup_factor": speedup,
        "results_match": results_match,
    }


def print_report(
    before_info: dict[str, Any],
    after_info: dict[str, Any],
    cleaning_log: dict[str, Any],
    analysis: dict[str, Any],
    benchmark: dict[str, Any],
    cleaned_csv_path: Path,
    summary_json_path: Path,
) -> None:
    """Print a concise, structured console report of the cleaning & analysis."""
    print("=" * 84)
    print("FADA Session 2 — Titanic Data Cleaning & Manipulation (NumPy + Pandas)")
    print("=" * 84)
    print(f"Raw Shape          : {before_info['rows']} rows x {before_info['columns']} cols")
    print(f"Cleaned Shape      : {after_info['rows']} rows x {after_info['columns']} cols")
    print(f"Exact Duplicates   : {cleaning_log['exact_duplicates_removed']} removed "
          f"(near-duplicates detected: {cleaning_log['near_duplicates_detected']})")
    print(f"Missing Before     : {before_info['total_missing_cells']} cells -> {cleaning_log['missing_before']}")
    print(f"Missing After      : {after_info['total_missing_cells']} cells")
    print(f"Overall Survival   : {analysis['overall_survival_rate_pct']:.2f}%")
    print(f"1st-Class F Surv.  : {analysis['filters']['first_class_female_survivors_count']} | "
          f"Children (<18): {analysis['filters']['children_under_18_count']} "
          f"({analysis['filters']['children_survival_rate_pct']:.2f}% survived)")

    print("-" * 84)
    print("Survival Rate by Pclass & Sex:")
    print(f"{'Class':<7} {'Sex':<8} {'Count':<7} {'Survived':<9} {'Rate %':<9} {'Avg Age':<9} {'Med Fare'}")
    for row in analysis["grouped_by_class_and_sex"]:
        print(
            f"{row['Pclass']:<7} {row['Sex']:<8} {row['passengers']:<7} "
            f"{row['survivors']:<9} {row['survival_rate_pct']:<9.2f} "
            f"{row['avg_age']:<9.2f} {row['median_fare']:.2f}"
        )

    print("-" * 84)
    print("Survival Rate by Embarked Port:")
    for row in analysis["grouped_by_embarked"]:
        print(
            f"  Port {row['Embarked']}: {row['passengers']:>3} passengers | "
            f"{row['survival_rate_pct']:>6.2f}% survived | Avg Fare: {row['avg_fare']:.2f}"
        )

    print("-" * 84)
    print("Top 5 Highest Fare Passengers:")
    for row in analysis["top_10_fares"][:5]:
        print(
            f"  ID {row['PassengerId']:>3} | Class {row['Pclass']} | {row['Sex']:<6} | "
            f"Fare {row['Fare']:>6.2f} | Survived: {row['SurvivedLabel']:<3} | {row['Name'][:32]}"
        )

    print("-" * 84)
    print(f"NumPy Vectorised vs Python Loop ({benchmark['formula']}):")
    print(f"  Benchmark Size   : {benchmark['benchmark_elements']:,} elements ({benchmark['repeat_factor']}x Titanic)")
    print(f"  Python Loop Time : {benchmark['python_loop_ms']:.3f} ms")
    print(f"  NumPy Vec. Time  : {benchmark['numpy_vectorised_ms']:.3f} ms")
    print(f"  Speedup          : {benchmark['speedup_factor']:.2f}x faster (match={benchmark['results_match']})")
    print("-" * 84)
    print(f"Saved Cleaned CSV  : {cleaned_csv_path}")
    print(f"Saved JSON Summary : {summary_json_path}")
    print("=" * 84)


def run_pipeline(
    input_csv: Path,
    cleaned_csv: Path,
    summary_json: Path,
    repeat_factor: int = 500,
) -> dict[str, Any]:
    """Execute the full inspection, cleaning, analysis, and benchmarking pipeline."""
    raw_df = load_dataset(input_csv)
    before_info = inspect_dataframe(raw_df)
    cleaned_df, cleaning_log = clean_titanic_data(raw_df)
    after_info = inspect_dataframe(cleaned_df)
    analysis = filter_sort_group_aggregate(cleaned_df)
    benchmark = benchmark_numpy_vs_loop(cleaned_df, repeat_factor=repeat_factor)

    cleaned_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_csv, index=False)

    summary = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_csv": input_csv.name,
            "cleaned_csv": cleaned_csv.name,
        },
        "inspection_before": before_info,
        "cleaning_log": cleaning_log,
        "inspection_after": after_info,
        "analysis": analysis,
        "numpy_vs_loop_benchmark": benchmark,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_report(
        before_info, after_info, cleaning_log, analysis, benchmark, cleaned_csv, summary_json
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, manipulate, aggregate, and benchmark the Titanic dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--cleaned-output", type=Path, default=DEFAULT_CLEANED_CSV)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--repeat", type=int, default=500, help="Benchmark repeat multiplier.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_pipeline(
        input_csv=args.input,
        cleaned_csv=args.cleaned_output,
        summary_json=args.summary_output,
        repeat_factor=args.repeat,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
