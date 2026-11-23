#!/usr/bin/env python3
"""Validate encounters.csv and save a separate copy without time-order violations.

Run with ``python3 scripts/validation.py`` or provide another CSV path.
The complete-case count requires every column to be nonmissing. A balanced
longitudinal panel additionally needs a defined entity and time period.
"""

import argparse
from datetime import datetime
from pathlib import Path
import re

import pandas as pd


TIMESTAMP_COLUMNS = (
    "triage_time",
    "md_assignment_time",
    "discharge_order_time",
    "departure_time",
)
LOCAL_DATETIME_PATTERN = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
)
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "encounters.csv"
DEFAULT_CLEAN_CSV = DEFAULT_CSV.parent / "data" / "interim" / "encounters_clean.csv"


def is_valid_local_datetime(value):
    """Require the README's exact format and a valid calendar date and time."""
    if pd.isna(value) or LOCAL_DATETIME_PATTERN.fullmatch(value) is None:
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def check_time_order(data):
    """Return four row-level checks of each end time against each start time.

    Input timestamps must be local ISO strings in the README's format. Equal
    times pass; a comparison with a missing or invalid timestamp returns pd.NA.
    """
    times = {}
    for column in TIMESTAMP_COLUMNS:
        values = data[column].astype("string")
        times[column] = values.where(values.map(is_valid_local_datetime))

    checks = {}
    for end in ("discharge_order_time", "departure_time"):
        for start in ("triage_time", "md_assignment_time"):
            # Valid fixed-width ISO strings have chronological sort order.
            checks[f"{end} >= {start}"] = times[end] >= times[start]
    return pd.DataFrame(checks, index=data.index).astype("boolean")


def validate(csv_path, output_path=DEFAULT_CLEAN_CSV):
    # Read strings so invalid values are retained for inspection. Empty and
    # whitespace-only fields, plus pandas' standard NA markers, count as missing.
    data = pd.read_csv(csv_path, dtype="string")
    data = data.replace(r"^\s*$", pd.NA, regex=True)
    required = {
        "encounter_id", "phys_id", "shift_id", "severity_score",
        *TIMESTAMP_COLUMNS,
    }
    absent = required.difference(data.columns)
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(sorted(absent))}")

    print(f"Dataset: {csv_path}")
    print(f"Total rows: {len(data):,}")

    # 1. Encounter IDs: exclude missing IDs from the duplicate check.
    ids = data["encounter_id"]
    missing_ids = int(ids.isna().sum())
    duplicate_rows = int(ids.dropna().duplicated(keep=False).sum())
    print("\n1. encounter_id")
    print(f"Unique among nonmissing IDs: {duplicate_rows == 0}")
    print(f"Missing IDs: {missing_ids:,}")
    print(f"Rows with duplicated IDs (including all occurrences): {duplicate_rows:,}")
    print(f"Unique and not missing: {duplicate_rows == 0 and missing_ids == 0}")

    # 2. Missing timestamps are counted separately from malformed values.
    timestamp_results = []
    for column in TIMESTAMP_COLUMNS:
        values = data[column]
        valid = values.map(is_valid_local_datetime).astype(bool)
        present = values.notna()
        valid_values = values[valid]
        # Fixed-width, timezone-free ISO strings sort chronologically.
        timestamp_results.append({
            "variable": column,
            "valid": int(valid.sum()),
            "missing": int((~present).sum()),
            "invalid_nonmissing": int((present & ~valid).sum()),
            "min": valid_values.min() if len(valid_values) else "N/A",
            "max": valid_values.max() if len(valid_values) else "N/A",
        })
    print("\n2. Local datetimes: YYYY-MM-DDTHH:MM:SS (min/max of valid values)")
    print(pd.DataFrame(timestamp_results).to_string(index=False))

    # 3. Severity is a numeric percentile, inclusive of both endpoints.
    severity_raw = data["severity_score"]
    severity = pd.to_numeric(severity_raw, errors="coerce")
    nonnumeric = severity_raw.notna() & severity.isna()
    out_of_range = severity.notna() & ~severity.between(0, 100)
    print("\n3. severity_score")
    print(f"Missing: {severity_raw.isna().sum():,}")
    print(f"Nonnumeric: {nonnumeric.sum():,}")
    print(f"Outside [0, 100]: {out_of_range.sum():,}")
    print(f"All nonmissing values numeric and within [0, 100]: "
          f"{not (nonnumeric | out_of_range).any()}")
    print(f"Numeric min: {severity.min()}; numeric max: {severity.max()}")

    # 4. Complete cases are distinct from a balanced longitudinal panel.
    complete_rows = int(data.notna().all(axis=1).sum())
    print("\n4. Rows remaining when every variable is required to be nonmissing")
    print(f"Complete-case rows: {complete_rows:,}")
    print(f"Rows excluded for missing values: {len(data) - complete_rows:,}")
    print("A balanced longitudinal panel needs an entity and time-period definition;")
    print("the complete-case count alone does not establish panel balance.")

    # 5. Count missing values in every original column, before any filtering.
    print("\n5. Missing count by variable (original dataset)")
    print(data.isna().sum().rename("missing_count").to_string())

    # 6. Both end times must be at or after both start times.
    order_checks = check_time_order(data)
    order_summary = pd.DataFrame({
        "checked": order_checks.notna().sum(),
        "passed": order_checks.fillna(False).sum(),
        "violations": order_checks.eq(False).fillna(False).sum(),
        "missing_or_invalid": order_checks.isna().sum(),
    }).rename_axis("comparison")
    all_pass = order_checks.fillna(False).all(axis=1)
    any_violation = order_checks.eq(False).fillna(False).any(axis=1)
    indeterminate = ~all_pass & ~any_violation
    print("\n6. Discharge order and departure >= triage and MD assignment")
    print(order_summary.to_string())
    print(f"Rows passing all four comparisons: {all_pass.sum():,}")
    print(f"Rows with at least one violation: {any_violation.sum():,}")
    print(f"Rows indeterminate due to missing/invalid times: {indeterminate.sum():,}")
    if any_violation.any():
        print("First 10 encounters with violations:")
        print(data.loc[any_violation, ["encounter_id", *TIMESTAMP_COLUMNS]]
              .head(10).to_string(index=False))

    # Retain indeterminate rows: missing timestamps alone are not violations.
    cleaned = data.loc[~any_violation].copy()
    output_path = Path(output_path)
    if output_path.resolve() == Path(csv_path).resolve():
        raise ValueError("The cleaned output must not overwrite the source CSV.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False, na_rep="NA")
    print(f"\nSaved {len(cleaned):,} rows to {output_path}")
    print(f"Removed {any_violation.sum():,} rows with known time-order violations.")
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_CSV)
    args = parser.parse_args()
    validate(args.csv_path, args.output)


if __name__ == "__main__":
    main()
