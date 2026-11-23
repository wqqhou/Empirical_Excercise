#!/usr/bin/env python3
"""Describe pre/on-shift LOS composition using fixed five-patient census bins.

Run after manipulation.py and regression.py. The default reuses the original
common regression sample; --sample all-assigned uses every complete assigned
encounter instead. Census is always the stored whole-ED assigned_census and is
never recomputed within the sample or either shift group.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
BIN_WIDTH = 5
PRE_COLOR = "#d55e00"
ON_COLOR = "#0072b2"
OBSERVED_COLOR = "#333333"
STANDARDIZED_COLOR = "#009e73"


def load_sample(features_path, sample_ids_path=None):
    """Select saved common-sample IDs or all complete assigned encounters."""
    columns = ["encounter_id", "assigned_census", "LOS", "elapsed_shift_minutes"]
    data = pd.read_csv(features_path, usecols=columns, dtype={"encounter_id": "string"})
    if data["encounter_id"].isna().any() or data["encounter_id"].duplicated().any():
        raise ValueError("Feature data must have unique, nonmissing encounter IDs.")
    if sample_ids_path is not None:
        ids = pd.read_csv(sample_ids_path, dtype={"encounter_id": "string"})["encounter_id"]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("Sample IDs must be unique and nonmissing.")
        missing_ids = ~ids.isin(data["encounter_id"])
        if missing_ids.any():
            raise ValueError(f"{missing_ids.sum():,} sample IDs are absent from the features.")
        data = data.set_index("encounter_id").loc[ids].reset_index()
    else:
        data = data.dropna(subset=columns[1:]).copy()
    values = data[columns[1:]].to_numpy(dtype=float)
    if data.empty or not np.isfinite(values).all():
        raise ValueError("The selected sample must be nonempty and complete on all three variables.")
    census = data["assigned_census"]
    if not ((census >= 1) & (census == np.floor(census))).all():
        raise ValueError("Assigned census must contain positive integer patient counts.")
    if (data["LOS"] < 0).any():
        raise ValueError("LOS must be nonnegative in the cleaned cohort.")
    return data


def summarize_bins(data, min_group_n=30):
    """Summarize five-patient bins and standardize to the sample-wide pre share.

    Bins are left-closed intervals [0,5), [5,10), ...; integer labels are 0-4,
    5-9, etc. On-shift includes assignments exactly at scheduled shift start.
    Empty groups are sparse; standardized means require both groups to meet the
    minimum. An absent group contributes zero to the actual-share reconstruction.
    """
    if min_group_n < 1:
        raise ValueError("The minimum group count must be positive.")
    work = data.copy()
    work["bin_lower"] = (work["assigned_census"] // BIN_WIDTH).astype(int) * BIN_WIDTH
    work["pre_shift"] = work["elapsed_shift_minutes"] < 0
    p_bar = float(work["pre_shift"].mean())
    bins = pd.Index(np.arange(work["bin_lower"].min(),
                              work["bin_lower"].max() + BIN_WIDTH, BIN_WIDTH),
                    name="bin_lower")
    summary = work.groupby("bin_lower").agg(
        n_encounters=("LOS", "size"), mean_LOS=("LOS", "mean"),
        census_min_observed=("assigned_census", "min"),
        census_max_observed=("assigned_census", "max"),
    ).reindex(bins)
    for name, mask in (("pre", work["pre_shift"]), ("on", ~work["pre_shift"])):
        group = work.loc[mask].groupby("bin_lower")["LOS"].agg(["size", "mean"])
        summary[f"n_{name}"] = group["size"].reindex(bins, fill_value=0)
        summary[f"mean_{name}"] = group["mean"].reindex(bins)
        summary[f"sparse_{name}"] = summary[f"n_{name}"] < min_group_n
    summary["n_encounters"] = summary["n_encounters"].fillna(0).astype(int)
    assert (summary["n_pre"] + summary["n_on"]).equals(summary["n_encounters"])
    denominator = summary["n_encounters"].replace(0, np.nan)
    summary["pre_shift_proportion"] = summary["n_pre"] / denominator
    summary["p_bar"] = p_bar
    summary["min_group_n"] = min_group_n
    summary["sparse_any_group"] = summary["sparse_pre"] | summary["sparse_on"]
    summary["standardization_eligible"] = ~summary["sparse_any_group"]
    summary["standardized_mean"] = (
        p_bar * summary["mean_pre"] + (1 - p_bar) * summary["mean_on"]
    ).where(summary["standardization_eligible"])
    # Zero weight times an undefined absent-group mean contributes zero.
    summary["actual_share_weighted_mean"] = (
        summary["pre_shift_proportion"] * summary["mean_pre"].fillna(0)
        + (1 - summary["pre_shift_proportion"]) * summary["mean_on"].fillna(0)
    )
    summary["reconstruction_error"] = summary["actual_share_weighted_mean"] - summary["mean_LOS"]
    populated = summary["n_encounters"] > 0
    if not np.allclose(summary.loc[populated, "actual_share_weighted_mean"],
                       summary.loc[populated, "mean_LOS"], rtol=1e-12, atol=1e-10):
        raise AssertionError("Actual-share weighted group means do not reproduce overall means.")
    summary = summary.reset_index()
    summary.insert(1, "bin_upper", summary["bin_lower"] + BIN_WIDTH - 1)
    summary.insert(2, "bin_midpoint", (summary["bin_lower"] + summary["bin_upper"]) / 2)
    summary.insert(3, "bin_label", summary["bin_lower"].astype(str) + "–"
                   + summary["bin_upper"].astype(str))
    return summary


def plot_composition(summary, data, figure_path, sample_name):
    """Create one three-panel descriptive figure using the same bins throughout."""
    p_bar = float(summary["p_bar"].iloc[0])
    min_group_n = int(summary["min_group_n"].iloc[0])
    x = summary["bin_midpoint"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)
    fig.suptitle("Shift timing and ED census: descriptive comparisons", fontsize=16, y=0.985)

    axes[0].plot(x, summary["pre_shift_proportion"], color=PRE_COLOR,
                 marker="o", linewidth=2, label="Pre-shift share within bin")
    axes[0].axhline(p_bar, color=PRE_COLOR, linestyle="--", alpha=0.55,
                    label=f"Sample-wide pre-shift share: {p_bar:.2%}")
    axes[0].set_title("A  |  Pre-shift assignment proportion", loc="left", fontweight="bold")
    axes[0].set_ylabel("Pre-shift assignments")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    upper = min(1.0, max(0.3, summary["pre_shift_proportion"].max() * 1.2))
    axes[0].set_ylim(0, upper)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)

    for name, label, color in (("pre", "Pre-shift: elapsed < 0", PRE_COLOR),
                                ("on", "On-shift: elapsed ≥ 0", ON_COLOR)):
        sparse = summary[f"sparse_{name}"]
        axes[1].plot(x, summary[f"mean_{name}"].where(~sparse), color=color,
                     marker="o", linewidth=2, label=label)
        observed_sparse = sparse & summary[f"mean_{name}"].notna()
        if observed_sparse.any():
            axes[1].scatter(x[observed_sparse], summary.loc[observed_sparse, f"mean_{name}"],
                            facecolors="none", edgecolors=color, s=45,
                            label=f"Sparse {name}-shift group (n < {min_group_n})")
    axes[1].set_title("B  |  Mean LOS by assignment timing", loc="left", fontweight="bold")
    axes[1].set_ylabel("Mean LOS (minutes)")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)

    axes[2].plot(x, summary["mean_LOS"], color=OBSERVED_COLOR, marker="o",
                 linewidth=2, label="Observed overall mean")
    axes[2].plot(x, summary["standardized_mean"], color=STANDARDIZED_COLOR,
                 marker="s", linestyle="--", linewidth=2,
                 label=f"Composition-standardized: {p_bar:.2%} pre-shift")
    axes[2].set_title("C  |  Observed and composition-standardized mean LOS",
                      loc="left", fontweight="bold")
    axes[2].set_ylabel("Mean LOS (minutes)")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc="upper left", frameon=False, fontsize=9)
    axes[2].set_xlabel("Original whole-ED assigned census at MD assignment (five-patient bins)")
    axes[2].set_xticks(x, summary["bin_label"], rotation=45 if len(summary) > 14 else 0)
    for ax in axes:
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    n_pre = int(summary["n_pre"].sum())
    n_on = int(summary["n_on"].sum())
    n_sparse = int(summary["sparse_any_group"].sum())
    sparse_note = (f"{n_sparse} bins have a sparse group; hollow markers flag observed sparse means."
                   if n_sparse else "No groups are sparse in this sample.")
    caption = (
        f"Descriptive comparisons. Sample: {sample_name}, N = {len(data):,}; "
        f"pre-shift n = {n_pre:,}, on-shift n = {n_on:,}.\n"
        f"LOS = discharge order − MD assignment (minutes). Pre-shift: elapsed shift minutes < 0; "
        "on-shift: ≥ 0, including exact zeros.\n"
        f"Stored whole-ED census is unchanged (observed range {data['assigned_census'].min():g}–"
        f"{data['assigned_census'].max():g}); counts include self, with exits before simultaneous entries.\n"
        f"Bins are [0,5), [5,10), … . Standardized mean = {p_bar:.6f} × mean_pre + "
        f"{1 - p_bar:.6f} × mean_on.\n"
        f"Standardization requires ≥ {min_group_n} encounters in each group per bin. {sparse_note}"
    )
    fig.text(0.07, 0.018, caption, ha="left", va="bottom", fontsize=8, linespacing=1.6, color="0.25")
    fig.tight_layout(rect=(0.01, 0.145, 1, 0.96), h_pad=2)
    fig.savefig(figure_path, dpi=180)
    fig.savefig(figure_path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "data/interim/encounters_features.csv")
    parser.add_argument("--sample", choices=("common", "all-assigned"), default="common")
    parser.add_argument("--sample-ids", type=Path,
                        default=ROOT / "results/regressions/regression_sample_ids.csv")
    parser.add_argument("--min-group-n", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/interim")
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if args.min_group_n < 1:
        parser.error("--min-group-n must be positive.")
    data = load_sample(args.features, args.sample_ids if args.sample == "common" else None)
    summary = summarize_bins(data, args.min_group_n)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "shift_composition_bins.csv"
    figure_path = args.figure_dir / "shift_composition.png"
    summary.to_csv(summary_path, index=False, na_rep="NA")
    sample_name = ("original common sample (single-census bins n ≥ 500)"
                   if args.sample == "common" else "all complete assigned encounters")
    plot_composition(summary, data, figure_path, sample_name)
    print(f"Sample: {sample_name}; N = {len(data):,}")
    print(f"Pre-shift share p_bar: {summary['p_bar'].iloc[0]:.10f}")
    print(f"Five-patient bins: {len(summary)}; sparse-group bins: {summary['sparse_any_group'].sum()}")
    print(f"Maximum actual-share reconstruction error: {summary['reconstruction_error'].abs().max():.3e} minutes")
    print(f"Bin summary: {summary_path}")
    print(f"Figure: {figure_path} (also PDF)")


if __name__ == "__main__":
    main()
