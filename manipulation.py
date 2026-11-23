#!/usr/bin/env python3
"""Calculate encounter durations, censuses, and mean/percentile LOS charts.

Run validation.py first, then ``python3 scripts/manipulation.py``.
Durations are in minutes. Missing values are written as NA in output CSVs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from validation import DEFAULT_CLEAN_CSV, TIMESTAMP_COLUMNS, is_valid_local_datetime


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES_CSV = ROOT / "data" / "interim" / "encounters_features.csv"
DEFAULT_SHIFTS_CSV = ROOT / "physician_shifts.csv"
DEFAULT_FIGURE_DIR = ROOT / "figures"
ISO = "%Y-%m-%dT%H:%M:%S"
MIN_ASSIGNED_BIN = 500


def census_at_entry(entry, exit_time):
    """Count patients present at each entry, including the entering patient.

    Only intervals with both endpoints observed contribute to this census.
    Missing either endpoint yields NA for that encounter. At a shared timestamp,
    exits precede entries; simultaneous positive-duration entries share a count.
    Thus another patient is present when entry <= time < exit. A zero-length
    stay counts itself at its entry, but does not count toward anyone else's
    census. This preserves self-inclusion even when entry equals exit.
    """
    if not entry.index.equals(exit_time.index):
        raise ValueError("Entry and exit timestamps must have matching indexes.")
    observed = entry.notna() & exit_time.notna()
    if (exit_time[observed] < entry[observed]).any():
        raise ValueError("Remove intervals whose exit precedes entry before computing census.")

    census = pd.Series(pd.NA, index=entry.index, dtype="Int64")
    starts = entry.loc[observed].to_numpy()
    ends = exit_time.loc[observed].to_numpy()
    # Both searches include events at the entry timestamp: subtract every exit
    # at that time before measuring occupancy after all entries at that time.
    counts = (np.searchsorted(np.sort(starts), starts, side="right")
              - np.searchsorted(np.sort(ends), starts, side="right"))
    counts += (starts == ends).astype(int)
    census.loc[observed] = counts
    return census


def add_encounter_features(data):
    """Return a new dataframe with minute durations and two nullable censuses."""
    result = data.copy()
    times = {}
    for column in TIMESTAMP_COLUMNS:
        values = data[column].astype("string")
        invalid = values.notna() & ~values.map(is_valid_local_datetime)
        if invalid.any():
            raise ValueError(f"{column}: {invalid.sum():,} invalid local datetime strings")
        times[column] = pd.to_datetime(values, format=ISO)

    durations = {
        "LOS": ("discharge_order_time", "md_assignment_time"),
        "assign_wait": ("md_assignment_time", "triage_time"),
        "post_delay": ("departure_time", "discharge_order_time"),
        "total_LOS": ("departure_time", "triage_time"),
    }
    for name, (end, start) in durations.items():
        result[name] = ((times[end] - times[start]).dt.total_seconds() / 60).astype("Float64")

    result["assigned_census"] = census_at_entry(
        times["md_assignment_time"], times["discharge_order_time"]
    )
    result["triage_census"] = census_at_entry(
        times["triage_time"], times["departure_time"]
    )
    return result


def add_physician_features(data, shifts):
    """Add the assigned physician's active patient count and elapsed shift minutes.

    Physician census uses the full cleaned cohort across all of a physician's
    shifts, with the same event ties and self-inclusion as department census.
    Elapsed time is assignment minus the linked shift start; negatives are kept.
    """
    result = data.copy()
    assigned = pd.to_datetime(data["md_assignment_time"], format=ISO)
    discharged = pd.to_datetime(data["discharge_order_time"], format=ISO)
    physician_census = pd.Series(pd.NA, index=data.index, dtype="Int64")
    for indexes in data.groupby("phys_id", sort=False).groups.values():
        physician_census.loc[indexes] = census_at_entry(
            assigned.loc[indexes], discharged.loc[indexes]
        )
    result["physician_assigned_census"] = physician_census

    if shifts["shift_id"].isna().any() or shifts["shift_id"].duplicated().any():
        raise ValueError("Physician shifts must have unique, nonmissing shift_id values.")
    shift_lookup = shifts.set_index("shift_id")
    unknown_shift = data["shift_id"].notna() & ~data["shift_id"].isin(shift_lookup.index)
    if unknown_shift.any():
        raise ValueError(f"{unknown_shift.sum():,} encounters have an unknown shift_id.")
    shift_physician = data["shift_id"].map(shift_lookup["phys_id"])
    mismatch = (data["phys_id"].notna() & shift_physician.notna()
                & data["phys_id"].ne(shift_physician))
    if mismatch.any():
        raise ValueError(f"{mismatch.sum():,} encounter/shift physician IDs disagree.")

    shift_starts = shifts["shift_begin_time"].astype("string")
    invalid = shift_starts.notna() & ~shift_starts.map(is_valid_local_datetime)
    if invalid.any():
        raise ValueError(f"{invalid.sum():,} invalid shift_begin_time strings.")
    result["shift_begin_time"] = data["shift_id"].map(shift_lookup["shift_begin_time"])
    start = pd.to_datetime(result["shift_begin_time"], format=ISO)
    result["elapsed_shift_minutes"] = ((assigned - start).dt.total_seconds() / 60).astype("Float64")
    return result


def plot_mean_los(data, census_column, los_column, figure_path, summary_path,
                  title, xlabel, ylabel, overlays=(), min_bin=1):
    """Plot mean durations, retaining bins with at least min_bin observed LOSs."""
    observed = data[[census_column, los_column]].dropna()
    summary = (observed.groupby(census_column)[los_column]
               .agg(mean_LOS="mean", n_encounters="size").reset_index())
    for column, label, color, linestyle in overlays:
        overlay = (data.groupby(census_column)[column]
                   .agg(**{f"mean_{column}": "mean", f"n_{column}": "count"})
                   .reset_index())
        summary = summary.merge(overlay, on=census_column, how="left")
    summary = summary.loc[summary["n_encounters"] >= min_bin].copy()
    summary.to_csv(summary_path, index=False, na_rep="NA")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(summary[census_column].to_numpy(dtype=float),
            summary["mean_LOS"].to_numpy(dtype=float),
            color="#225ea8", linewidth=1.8, marker="o", markersize=2.5,
            label="Total LOS (triage to departure)" if los_column == "total_LOS" else "LOS")
    mean_columns = ["mean_LOS"]
    for column, label, color, linestyle in overlays:
        ax.plot(summary[census_column].to_numpy(dtype=float),
                summary[f"mean_{column}"].to_numpy(dtype=float),
                color=color, linestyle=linestyle, linewidth=1.8, label=label)
        mean_columns.append(f"mean_{column}")
    if overlays:
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if not (summary[mean_columns] < 0).any(axis=None):
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    sample_note = f"N = {summary['n_encounters'].sum():,}."
    if overlays:
        sample_note = (f"Total LOS N = {summary['n_encounters'].sum():,}; "
                       + "; ".join(f"{column} N = {summary[f'n_{column}'].sum():,}"
                                   for column, *_ in overlays)
                       + ". Missing values excluded separately per series.")
    bin_note = (f"bins with at least {min_bin:,} encounters"
                if min_bin > 1 else "all bins retained")
    fig.text(0.08, 0.02,
             f"Mean per integer census; {bin_note}. "
             + ("\n" if overlays else "") + sample_note + "\n"
             "Exits precede simultaneous entries; census includes the patient.",
             fontsize=8 if overlays else 9, color="0.3")
    fig.tight_layout(rect=(0, 0.12 if overlays else 0.08, 1, 1))
    fig.savefig(figure_path, dpi=180)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)
    return summary


def plot_assigned_los_quantiles(data, figure_path, summary_path,
                                min_bin=MIN_ASSIGNED_BIN):
    """Plot within-bin LOS percentiles using linear quantile interpolation."""
    observed = data[["assigned_census", "LOS"]].dropna()
    grouped = observed.groupby("assigned_census")["LOS"]
    quantiles = (grouped.quantile([0.25, 0.5, 0.75], interpolation="linear")
                 .unstack().rename(columns={0.25: "LOS_p25", 0.5: "LOS_p50",
                                             0.75: "LOS_p75"}))
    summary = grouped.size().rename("n_encounters").to_frame().join(quantiles)
    summary = summary.loc[summary["n_encounters"] >= min_bin].reset_index()
    summary.to_csv(summary_path, index=False, na_rep="NA")

    fig, ax = plt.subplots(figsize=(10, 6))
    for column, label, color, linestyle in (
        ("LOS_p25", "25th percentile", "#1b9e77", "--"),
        ("LOS_p50", "50th percentile (median)", "#225ea8", "-"),
        ("LOS_p75", "75th percentile", "#d95f02", "-."),
    ):
        ax.plot(summary["assigned_census"].to_numpy(dtype=float),
                summary[column].to_numpy(dtype=float), label=label,
                color=color, linestyle=linestyle, linewidth=1.8)
    ax.set(title="Assigned-patient census and LOS percentiles",
           xlabel="Assigned-patient census at MD assignment (patients)",
           ylabel="LOS: MD assignment to discharge order (minutes)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    fig.text(0.08, 0.02,
             f"Integer census bins with at least {min_bin:,} encounters. "
             f"N = {summary['n_encounters'].sum():,}.\n"
             "Percentiles use linear interpolation; missing LOS values are excluded.\n"
             "Exits precede simultaneous entries; census includes the patient.",
             fontsize=8, color="0.3")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(figure_path, dpi=180)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CLEAN_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--shifts", type=Path, default=DEFAULT_SHIFTS_CSV)
    args = parser.parse_args()
    if not args.csv_path.exists():
        parser.error(f"Input not found: {args.csv_path}. Run scripts/validation.py first.")
    if args.output.resolve() == args.csv_path.resolve():
        parser.error("The feature output must not overwrite its input CSV.")

    data = pd.read_csv(args.csv_path, dtype="string")
    data = data.replace(r"^\s*$", pd.NA, regex=True)
    enriched = add_encounter_features(data)
    shifts = pd.read_csv(args.shifts, dtype="string").replace(r"^\s*$", pd.NA, regex=True)
    enriched = add_physician_features(enriched, shifts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(args.output, index=False, na_rep="NA")

    charts = (
        ("assigned_census", "LOS", "assigned_census_los",
         "Assigned-patient census and length of stay",
         "Assigned-patient census at MD assignment (patients)",
         "Mean LOS: MD assignment to discharge order (minutes)"),
        ("triage_census", "total_LOS", "triage_census_los",
         "ED census, total LOS, assignment wait, and post-discharge delay",
         "ED census at triage (patients)",
         "Mean duration (minutes)"),
    )
    for census, los, stem, title, xlabel, ylabel in charts:
        figure_path = args.figure_dir / f"{stem}.png"
        summary_path = args.output.parent / f"{stem}.csv"
        overlays = ()
        if census == "triage_census":
            overlays = (
                ("assign_wait", "Assignment wait (triage to assignment)", "#d95f02", "--"),
                ("post_delay", "Post-discharge delay (discharge order to departure)", "#1b9e77", "-."),
            )
        plot_mean_los(enriched, census, los, figure_path, summary_path,
                      title, xlabel, ylabel, overlays=overlays,
                      min_bin=MIN_ASSIGNED_BIN if census == "assigned_census" else 1)
        print(f"Chart: {figure_path} (also saved as PDF)")
        print(f"Chart values: {summary_path}")

    quantile_figure = args.figure_dir / "assigned_census_los_quantiles.png"
    quantile_summary = args.output.parent / "assigned_census_los_quantiles.csv"
    quantiles = plot_assigned_los_quantiles(enriched, quantile_figure, quantile_summary)
    print(f"Chart: {quantile_figure} (also saved as PDF)")
    print(f"Chart values: {quantile_summary}")
    print(f"Assigned-census charts: {len(quantiles):,} bins with at least "
          f"{MIN_ASSIGNED_BIN:,} encounters; N = {quantiles['n_encounters'].sum():,}.")

    print(f"Saved {len(enriched):,} rows to {args.output}")
    derived = ["LOS", "assign_wait", "post_delay", "total_LOS",
               "assigned_census", "triage_census", "physician_assigned_census",
               "elapsed_shift_minutes"]
    print("\nMissing values in derived columns:")
    print(enriched[derived].isna().sum().to_string())
    print("\nNegative durations retained outside the four exclusion checks:")
    for column in ("assign_wait", "post_delay"):
        print(f"{column}: {(enriched[column] < 0).sum():,}")
    print(f"Assignments before linked shift start (retained): "
          f"{(enriched['elapsed_shift_minutes'] < 0).sum():,}")


if __name__ == "__main__":
    main()
