#!/usr/bin/env python3
"""Fit LOS regressions with two-way physician/calendar-week clustered inference.

Run after manipulation.py. By default, use assigned-census bins containing at
least 500 encounters with observed LOS. Use --min-bin 1 to include all bins.
Only NumPy and pandas are required; date fixed effects are absorbed without
constructing a large matrix of date indicators.
Also refit M4 and M5 on the original common sample restricted to assignments
strictly after scheduled shift start, without recomputing census or bin membership.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inference_utils import student_t_critical, student_t_pvalue


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "interim" / "encounters_features.csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "regressions"
CHUNK_SIZE = 8192
MODEL_SPECS = (
    {"model": "M1", "description": "Assigned census", "numeric": ["assigned_census"],
     "date_fe": False, "categories": []},
    {"model": "M2", "description": "M1 + severity", "numeric": ["assigned_census", "severity_score"],
     "date_fe": False, "categories": []},
    {"model": "M3", "description": "M2 + date and assignment-hour fixed effects",
     "numeric": ["assigned_census", "severity_score"],
     "date_fe": True, "categories": ["assignment_hour"]},
    {"model": "M4", "description": "M3 + physician-ID fixed effects",
     "numeric": ["assigned_census", "severity_score"],
     "date_fe": True, "categories": ["assignment_hour", "phys_id"]},
    {"model": "M5", "description": "M4 + minutes since shift start",
     "numeric": ["assigned_census", "severity_score", "elapsed_shift_minutes"],
     "date_fe": True, "categories": ["assignment_hour", "phys_id"]},
)


def prepare_sample(data, min_bin=500):
    """Apply the bin rule, then require the union of all five models' variables."""
    if min_bin < 1:
        raise ValueError("min_bin must be a positive integer.")
    required = ["encounter_id", "LOS", "assigned_census", "severity_score", "phys_id",
                "elapsed_shift_minutes", "md_assignment_time"]
    absent = set(required).difference(data.columns)
    if absent:
        raise ValueError(f"Missing columns: {', '.join(sorted(absent))}. Run manipulation.py first.")
    sample = data[required].copy()
    numeric = ["LOS", "assigned_census", "severity_score", "phys_id", "elapsed_shift_minutes"]
    for column in numeric:
        sample[column] = pd.to_numeric(sample[column], errors="coerce")
        sample[column] = sample[column].where(np.isfinite(sample[column]))
    assignment = pd.to_datetime(sample["md_assignment_time"],
                                format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    sample["assignment_date"] = assignment.dt.strftime("%Y-%m-%d")
    sample["assignment_hour"] = assignment.dt.hour
    week_start = assignment.dt.normalize() - pd.to_timedelta(assignment.dt.dayofweek, unit="D")
    sample["assignment_week"] = week_start.dt.strftime("%Y-%m-%d")

    # Count bin membership in the full cleaned cohort before complete-case
    # selection. Census itself was also computed on that full cohort.
    bin_counts = sample.dropna(subset=["assigned_census", "LOS"]).groupby("assigned_census").size()
    retained_bins = bin_counts.index[bin_counts >= min_bin]
    in_bins = sample["assigned_census"].isin(retained_bins)
    complete = sample[numeric + ["encounter_id", "assignment_date", "assignment_hour"]].notna().all(axis=1)
    metadata = {
        "source_rows": len(data),
        "min_bin": min_bin,
        "retained_census_bins": len(retained_bins),
        "rows_in_retained_bins": int(in_bins.sum()),
        "rows_removed_for_incomplete_model_variables": int((in_bins & ~complete).sum()),
    }
    sample = sample.loc[in_bins & complete].reset_index(drop=True)
    if sample.empty:
        raise ValueError("No encounters remain in the common regression sample.")
    sample["assignment_hour"] = sample["assignment_hour"].astype(int)
    if not np.equal(sample["phys_id"], np.floor(sample["phys_id"])).all():
        raise ValueError("phys_id must contain integer physician identifiers.")
    sample["phys_id"] = sample["phys_id"].astype(int)
    if sample["encounter_id"].duplicated().any():
        raise ValueError("The regression sample contains duplicate encounter IDs.")
    metadata["common_sample_rows"] = len(sample)
    return sample, metadata


def cluster_variance_diagonals(sample, residual, gram, design_chunk, centers, scales,
                               n_parameters, date_codes=None, date_counts=None,
                               date_mean_x=None):
    """Two-way cluster variances for original-unit, treatment-coded coefficients.

    Use physician + assignment-calendar-week - physician/week intersection,
    applying G/(G-1) * (N-1)/(N-p) separately to each component. This matches the
    conventional CR1 rule in statsmodels' cov_cluster_2groups implementation:
    https://www.statsmodels.org/stable/_modules/statsmodels/stats/sandwich_covariance.html

    Cluster influences for absorbed controls use (X'M_D X)^-1 X'M_D u_g.
    Date-intercept influences add their within-date residual scores. Sparse
    date/cluster score cells recover every date contrast variance without a
    dense matrix containing all date indicators or a full covariance matrix.
    """
    n_obs, n_columns = len(sample), gram.shape[0]
    physician_codes, physician_levels = pd.factorize(sample["phys_id"], sort=True)
    if "assignment_week" in sample:
        week = sample["assignment_week"]
    else:
        dates = pd.to_datetime(sample["assignment_date"])
        week = (dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    week_codes, week_levels = pd.factorize(week, sort=True)
    intersection_codes, intersection_levels = pd.factorize(
        physician_codes.astype(np.int64) * len(week_levels) + week_codes, sort=True
    )
    components = (
        (physician_codes, len(physician_levels), 1),
        (week_codes, len(week_levels), 1),
        (intersection_codes, len(intersection_levels), -1),
    )
    if min(len(physician_levels), len(week_levels)) < 2:
        raise ValueError("Two-way clustering requires at least two physicians and two weeks.")
    bread = np.linalg.solve(gram, np.eye(n_columns))
    bread = (bread + bread.T) / 2
    control_variances = np.zeros(n_columns)
    intercept_variance = 0.0
    date_variances = np.zeros(len(date_counts)) if date_codes is not None else None
    center_weights = np.zeros(n_columns)
    center_weights[:len(centers)] = centers / scales
    for codes, n_clusters, sign in components:
        scores = np.zeros((n_clusters, n_columns))
        for start in range(0, n_obs, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_obs)
            weighted_design = design_chunk(start, stop) * residual[start:stop, None]
            np.add.at(scores, codes[start:stop], weighted_design)
        if date_codes is not None:
            n_dates = len(date_counts)
            cell_keys, inverse = np.unique(codes.astype(np.int64) * n_dates + date_codes,
                                           return_inverse=True)
            cell_clusters, cell_dates = cell_keys // n_dates, cell_keys % n_dates
            cell_sum_u = np.bincount(inverse, weights=residual)
            np.add.at(scores, cell_clusters, -cell_sum_u[:, None] * date_mean_x[cell_dates])
        influence = scores @ bread
        control_covariance = influence.T @ influence
        diagonal = np.diag(control_covariance).copy()
        diagonal[:len(scales)] /= scales ** 2
        correction = n_clusters / (n_clusters - 1) * (n_obs - 1) / (n_obs - n_parameters)
        weight = sign * correction
        control_variances += weight * diagonal
        if date_codes is None:
            # The standardized intercept is the last control column.
            original_intercept_influence = influence[:, -1] - influence @ center_weights
            intercept_variance += weight * (original_intercept_influence @ original_intercept_influence)
        else:
            cell_influence = cell_sum_u / date_counts[cell_dates]
            direct_squares = np.bincount(cell_dates, weights=cell_influence ** 2,
                                        minlength=n_dates)
            baseline_scores = np.zeros(n_clusters)
            baseline_cells = cell_dates == 0
            baseline_scores[cell_clusters[baseline_cells]] = cell_influence[baseline_cells]
            direct_cross_baseline = np.bincount(
                cell_dates, weights=cell_influence * baseline_scores[cell_clusters],
                minlength=n_dates,
            )
            direct_control_cross = np.zeros((n_dates, n_columns))
            np.add.at(direct_control_cross, cell_dates,
                      cell_influence[:, None] * influence[cell_clusters])
            contrast_weights = date_mean_x - date_mean_x[0]
            contrast_quadratic = np.einsum(
                "ij,ij->i", contrast_weights @ control_covariance, contrast_weights
            )
            contrast_cross = np.einsum(
                "ij,ij->i", contrast_weights, direct_control_cross - direct_control_cross[0]
            )
            component_date_variances = (direct_squares + direct_squares[0]
                                       - 2 * direct_cross_baseline
                                       + contrast_quadratic - 2 * contrast_cross)
            component_date_variances[0] = 0.0  # Reference category is fixed at zero.
            date_variances += weight * component_date_variances
            intercept_weights = date_mean_x[0] + center_weights
            component_intercept_variance = (
                direct_squares[0] + intercept_weights @ control_covariance @ intercept_weights
                - 2 * intercept_weights @ direct_control_cross[0]
            )
            intercept_variance += weight * component_intercept_variance
    metadata = {
        "physician_clusters": len(physician_levels),
        "calendar_week_clusters": len(week_levels),
        "physician_week_clusters": len(intersection_levels),
        "inference_df": min(len(physician_levels), len(week_levels)) - 1,
    }
    return control_variances, float(intercept_variance), date_variances, metadata


def add_cluster_inference(coefficients, variance_by_term, inference_df):
    """Attach two-sided t inference; retain negative variance estimates as flags."""
    result = coefficients.copy()
    result["cluster_variance"] = result["term"].map(variance_by_term)
    estimated = ~result["is_reference"]
    negative = estimated & (result["cluster_variance"] < 0)
    valid = estimated & (result["cluster_variance"] >= 0)
    result["variance_status"] = "reference"
    result.loc[valid, "variance_status"] = "nonnegative"
    result.loc[negative, "variance_status"] = "negative_two_way_variance"
    result["cluster_se"] = np.nan
    result.loc[valid, "cluster_se"] = np.sqrt(result.loc[valid, "cluster_variance"])
    with np.errstate(divide="ignore", invalid="ignore"):
        result["t_stat"] = result["coefficient"] / result["cluster_se"]
    result["inference_df"] = inference_df
    result["p_value"] = [student_t_pvalue(value, inference_df) for value in result["t_stat"]]
    critical = student_t_critical(inference_df)
    result["ci_lower"] = result["coefficient"] - critical * result["cluster_se"]
    result["ci_upper"] = result["coefficient"] + critical * result["cluster_se"]
    result["significance"] = ""
    result.loc[result["p_value"] < 0.10, "significance"] = "*"
    result.loc[result["p_value"] < 0.05, "significance"] = "**"
    result.loc[result["p_value"] < 0.01, "significance"] = "***"
    return result


def fit_model(sample, spec):
    """OLS from chunked cross-products, with exact one-way date absorption.

    Continuous columns are standardized internally for conditioning and returned
    in their original units. Categorical controls use treatment coding. With date
    effects, solve (X'M_D X)b = X'M_D y and recover every date's intercept from
    its group means. Rank and residual degrees of freedom include all dates.
    """
    n_obs = len(sample)
    y = sample["LOS"].to_numpy(dtype=float)
    numeric_names = spec["numeric"]
    numeric = sample[numeric_names].to_numpy(dtype=float)
    centers = numeric.mean(axis=0)
    scales = numeric.std(axis=0)
    if (scales == 0).any():
        raise ValueError(f"{spec['model']}: a continuous predictor is constant.")
    standardized = (numeric - centers) / scales
    names = list(numeric_names)
    categories = []
    for column in spec["categories"]:
        levels = sorted(sample[column].unique().tolist())
        codes = pd.Categorical(sample[column], categories=levels).codes
        categories.append((column, levels, codes, len(names)))
        names.extend(f"{column}[{level}]" for level in levels[1:])
    if not spec["date_fe"]:
        names.append("Intercept")
    n_columns = len(names)

    def design_chunk(start, stop):
        design = np.zeros((stop - start, n_columns), dtype=float)
        design[:, :len(numeric_names)] = standardized[start:stop]
        for column, levels, codes, offset in categories:
            chunk_codes = codes[start:stop]
            included = chunk_codes > 0
            design[np.flatnonzero(included), offset + chunk_codes[included] - 1] = 1.0
        if not spec["date_fe"]:
            design[:, -1] = 1.0
        return design

    gram = np.zeros((n_columns, n_columns), dtype=float)
    cross_y = np.zeros(n_columns, dtype=float)
    date_levels = []
    if spec["date_fe"]:
        date_levels = sorted(sample["assignment_date"].unique().tolist())
        date_codes = pd.Categorical(sample["assignment_date"], categories=date_levels).codes
        date_counts = np.bincount(date_codes).astype(float)
        date_sum_y = np.bincount(date_codes, weights=y)
        date_sum_x = np.zeros((len(date_levels), n_columns), dtype=float)
    for start in range(0, n_obs, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, n_obs)
        design = design_chunk(start, stop)
        gram += design.T @ design
        cross_y += design.T @ y[start:stop]
        if spec["date_fe"]:
            np.add.at(date_sum_x, date_codes[start:stop], design)
    if spec["date_fe"]:
        date_mean_x = date_sum_x / date_counts[:, None]
        date_mean_y = date_sum_y / date_counts
        gram -= date_sum_x.T @ date_mean_x
        cross_y -= date_sum_x.T @ date_mean_y
    gram = (gram + gram.T) / 2
    eigenvalues = np.linalg.eigvalsh(gram)
    tolerance = np.finfo(float).eps * n_columns * max(abs(eigenvalues).max(), 1.0) * 100
    rank = int((eigenvalues > tolerance).sum())
    if rank != n_columns:
        raise ValueError(f"{spec['model']}: predictors are not jointly identifiable "
                         f"(rank {rank} of {n_columns}); coefficients are not unique.")
    beta = np.linalg.solve(gram, cross_y)
    n_parameters = rank + len(date_levels)
    if n_obs <= n_parameters:
        raise ValueError(f"{spec['model']}: no positive residual degrees of freedom.")

    numeric_beta = beta[:len(numeric_names)] / scales
    centering_offset = float(centers @ numeric_beta)
    if spec["date_fe"]:
        date_intercepts = date_mean_y - date_mean_x @ beta
        intercept = float(date_intercepts[0] - centering_offset)
    else:
        intercept = float(beta[-1] - centering_offset)

    # Compute SSE directly, rather than subtracting nearly equal sums of squares.
    sse = 0.0
    residuals = np.empty(n_obs)
    for start in range(0, n_obs, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, n_obs)
        predicted = design_chunk(start, stop) @ beta
        if spec["date_fe"]:
            predicted += date_intercepts[date_codes[start:stop]]
        residual = y[start:stop] - predicted
        residuals[start:stop] = residual
        sse += float(residual @ residual)
    centered_y = y - y.mean()
    tss = float(centered_y @ centered_y)
    if tss == 0:
        raise ValueError("LOS is constant; R-squared is undefined.")
    r_squared = 1 - sse / tss
    adjusted_r_squared = 1 - (sse / (n_obs - n_parameters)) / (tss / (n_obs - 1))

    coefficients = [{"model": spec["model"], "term": "Intercept",
                     "coefficient": intercept, "is_reference": False}]
    for name, coefficient in zip(numeric_names, numeric_beta):
        coefficients.append({"model": spec["model"], "term": name,
                             "coefficient": float(coefficient), "is_reference": False})
    for column, levels, codes, offset in categories:
        for position, level in enumerate(levels):
            coefficient = 0.0 if position == 0 else float(beta[offset + position - 1])
            coefficients.append({"model": spec["model"], "term": f"{column}[{level}]",
                                 "coefficient": coefficient, "is_reference": position == 0})
    if spec["date_fe"]:
        for position, level in enumerate(date_levels):
            coefficients.append({
                "model": spec["model"], "term": f"assignment_date[{level}]",
                "coefficient": float(date_intercepts[position] - date_intercepts[0]),
                "is_reference": position == 0,
            })
    numeric_coefficients = dict(zip(numeric_names, numeric_beta))
    category_references = {column: levels[0] for column, levels, _, _ in categories}
    summary = {
        "model": spec["model"], "specification": spec["description"],
        "n_obs": n_obs, "n_parameters": n_parameters, "df_resid": n_obs - n_parameters,
        "r_squared": r_squared, "adjusted_r_squared": adjusted_r_squared,
        "intercept": intercept,
        "assigned_census": numeric_coefficients["assigned_census"],
        "severity_score": numeric_coefficients.get("severity_score", np.nan),
        "elapsed_shift_minutes": numeric_coefficients.get("elapsed_shift_minutes", np.nan),
        "date_fixed_effects": bool(spec["date_fe"]),
        "assignment_hour_fixed_effects": "assignment_hour" in spec["categories"],
        "physician_fixed_effects": "phys_id" in spec["categories"],
        "reference_date": date_levels[0] if date_levels else "",
        "reference_hour": category_references.get("assignment_hour", ""),
        "reference_phys_id": category_references.get("phys_id", ""),
        "scaled_control_gram_condition_number": float(eigenvalues[-1] / eigenvalues[0]),
    }
    control_var, intercept_var, date_var, cluster_metadata = cluster_variance_diagonals(
        sample, residuals, gram, design_chunk, centers, scales, n_parameters,
        date_codes=date_codes if spec["date_fe"] else None,
        date_counts=date_counts if spec["date_fe"] else None,
        date_mean_x=date_mean_x if spec["date_fe"] else None,
    )
    variance_by_term = dict(zip(names, control_var))
    variance_by_term["Intercept"] = intercept_var
    if spec["date_fe"]:
        variance_by_term.update({f"assignment_date[{level}]": float(variance)
                                 for level, variance in zip(date_levels, date_var)})
    for column, levels, _, _ in categories:
        variance_by_term[f"{column}[{levels[0]}]"] = 0.0
    coefficients = add_cluster_inference(pd.DataFrame(coefficients), variance_by_term,
                                         cluster_metadata["inference_df"])
    summary.update(cluster_metadata)
    summary["negative_cluster_variance_count"] = int(
        coefficients["variance_status"].eq("negative_two_way_variance").sum()
    )
    indexed = coefficients.set_index("term")
    for name in ["Intercept", "assigned_census", "severity_score", "elapsed_shift_minutes"]:
        key = "intercept" if name == "Intercept" else name
        for field in ["cluster_se", "p_value", "ci_lower", "ci_upper", "significance"]:
            summary[f"{key}_{field}"] = indexed.loc[name, field] if name in indexed.index else np.nan
    return summary, coefficients


def write_report(summary, metadata, output_dir, specs=MODEL_SPECS):
    """Save a compact text table; the CSV contains every fixed-effect coefficient."""
    def format_estimate(row, column):
        if pd.isna(row[column]):
            return "--"
        standard_error = row[f"{column}_cluster_se"]
        error_text = "NA" if pd.isna(standard_error) else f"{standard_error:.6f}"
        stars = row[f"{column}_significance"]
        stars = "" if pd.isna(stars) else stars
        return f"{row[column]:.6f}{stars} ({error_text})"

    display = summary[["model", "n_obs"]].copy()
    for column in ["intercept", "assigned_census", "severity_score", "elapsed_shift_minutes"]:
        display[column] = [format_estimate(row, column) for _, row in summary.iterrows()]
    display["adjusted_r_squared"] = summary["adjusted_r_squared"].map(lambda x: f"{x:.8f}")
    table = display.to_string(index=False)
    last = summary.iloc[-1]
    lines = [
        "OLS regressions of assignment-to-discharge LOS (minutes)",
        "Coefficients with two-way physician/calendar-week clustered SEs in parentheses.",
        "Significance: *** p<0.01, ** p<0.05, * p<0.10; two-sided t inference.",
        "", table, "", "Model definitions:",
        *[f"{spec['model']}: {spec['description']}" for spec in specs],
        "", "Sample and conventions:",
        f"All {len(specs)} models in this table use the same {metadata['common_sample_rows']:,} encounters.",
        *([f"Original common sample: {metadata['original_common_sample_rows']:,}; "
           f"excluded {metadata['excluded_negative_shift']:,} negative and "
           f"{metadata['excluded_zero_shift']:,} zero elapsed-shift encounters."]
          if metadata.get("after_shift_start", False) else []),
        f"Assigned-census bins require >= {metadata['min_bin']:,} encounters with observed LOS/census",
        "in the full cleaned cohort, followed by common complete-case selection for all M5 variables.",
        f"Retained census bins: {metadata['retained_census_bins']:,}.",
        f"Rows removed from those bins for incomplete model variables: "
        f"{metadata['rows_removed_for_incomplete_model_variables']:,}.",
        "Calendar date and hour are taken from MD assignment time on the local clock.",
        "Intraday controls are categorical assignment-hour indicators (not a linear hour trend).",
        "Physician controls are physician-ID indicators. Physician workload is not an extra regressor.",
        "Shift control is assignment time minus recorded shift start, in minutes, entered linearly.",
        ("Assignments must be strictly later than scheduled shift start: elapsed_shift_minutes > 0. "
         "This is a subset of the original common sample; no bins or censuses are recomputed."
         if metadata.get("after_shift_start", False)
         else "Negative elapsed shift time and zero LOS are retained."),
        f"Treatment-code references: date {last['reference_date']}, hour {last['reference_hour']}, "
        f"physician {last['reference_phys_id']}.",
        "Intercepts correspond to zero continuous covariates and the reference categories, where present.",
        "Adjusted R-squared is overall 1 - [SSE/(N-p)]/[TSS/(N-1)]; p counts every estimated",
        "coefficient including the intercept and absorbed date fixed effects.",
        "Two-way covariance = CR1(physician) + CR1(calendar week) - CR1(physician x week).",
        "Each component uses its own G/(G-1) * (N-1)/(N-p) correction, counting all fixed effects in p.",
        "Calendar weeks are Monday-Sunday, keyed by their full Monday date from MD assignment time.",
        f"Clusters: physician={last['physician_clusters']}, week={last['calendar_week_clusters']}, "
        f"intersection={last['physician_week_clusters']}; t reference df={last['inference_df']}.",
        "Cluster variances can be negative under inclusion-exclusion. These estimates are retained",
        "and flagged; their SEs, p-values and intervals are NA, with no clipping or PSD adjustment.",
        "Negative estimated variances by model: "
        + ", ".join(f"{row.model}={row.negative_cluster_variance_count}" for row in summary.itertuples()),
        "All coefficients, including every fixed effect, are in coefficients.csv; reference-category",
        "rows are explicitly marked and fixed at zero rather than counted as estimated parameters.",
        "Sample encounter IDs are in regression_sample_ids.csv.",
        "Method references:",
        "https://www.statsmodels.org/stable/_modules/statsmodels/stats/sandwich_covariance.html",
        "https://www.statsmodels.org/stable/_modules/statsmodels/regression/linear_model.html",
    ]
    report = "\n".join(lines) + "\n"
    (output_dir / "regression_report.txt").write_text(report)
    print(report)


def run_models(sample, metadata, specs, output_dir):
    """Fit/export models for a fixed sample, preserving exact sample IDs."""
    summaries, coefficients = [], []
    for spec in specs:
        print(f"Fitting {spec['model']} on {len(sample):,} encounters...", flush=True)
        summary, model_coefficients = fit_model(sample, spec)
        summaries.append(summary)
        coefficients.append(model_coefficients)
    summary = pd.DataFrame(summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "model_summary.csv", index=False, na_rep="NA")
    pd.concat(coefficients, ignore_index=True).to_csv(output_dir / "coefficients.csv",
                                                     index=False, na_rep="NA")
    sample[["encounter_id"]].to_csv(output_dir / "regression_sample_ids.csv", index=False)
    write_report(summary, metadata, output_dir, specs)
    print(f"Outputs saved to {output_dir}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-bin", type=int, default=500)
    args = parser.parse_args()
    if args.min_bin < 1:
        parser.error("--min-bin must be a positive integer")
    data = pd.read_csv(args.csv_path, dtype="string")
    sample, metadata = prepare_sample(data, args.min_bin)
    run_models(sample, metadata, MODEL_SPECS, args.output_dir)
    after_shift_start = sample.loc[sample["elapsed_shift_minutes"] > 0].reset_index(drop=True)
    restricted_metadata = dict(metadata, after_shift_start=True,
                               original_common_sample_rows=len(sample),
                               common_sample_rows=len(after_shift_start),
                               excluded_negative_shift=int((sample["elapsed_shift_minutes"] < 0).sum()),
                               excluded_zero_shift=int((sample["elapsed_shift_minutes"] == 0).sum()))
    run_models(after_shift_start, restricted_metadata, MODEL_SPECS[3:],
               args.output_dir / "after_shift_start")


if __name__ == "__main__":
    main()
