#!/usr/bin/env python3
"""
Fit CSV data to a 4-parameter logistic (4PL) curve.

Model:
    y = Bottom + (Top - Bottom) / (1 + 10 ** ((x - LogIC50) * HillSlope))

Assumes x is log10(concentration).

Features:
    - Supports a single y column or multiple replicate y columns.
    - If replicate columns are present, the fit is performed across all replicate
      values (each replicate is treated as an individual observation).
    - Outputs a summary CSV containing x, mean, standard deviation, n, and the
      selected replicate values.
    - Saves a plot of mean +/- SD with the 4PL fit.
    - Saves a structured text report with best-fit values, 95% CI, and
      goodness-of-fit metrics.

Examples:
    python 4PL_fit.py data.csv
    python 4PL_fit.py data.csv --xcol "Log Concentration"
    python 4PL_fit.py data.csv --xcol x --ycol y
    python 4PL_fit.py data.csv --xcol x --ycols rep1 rep2 rep3
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, curve_fit, least_squares
from scipy.stats import f


PARAM_NAMES = ["Top", "Bottom", "LogIC50", "HillSlope"]


@dataclass
class PreparedData:
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_plot: np.ndarray
    y_mean: np.ndarray
    y_sd: np.ndarray
    n_reps: np.ndarray
    summary_df: pd.DataFrame
    x_label: str
    y_label: str
    x_name: str
    y_names: List[str]


def four_pl(x: np.ndarray, top: float, bottom: float, log_ic50: float, hill_slope: float) -> np.ndarray:
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((x - log_ic50) * hill_slope))


def format_value(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:.10g}"


def format_ci(ci: Tuple[float, float]) -> str:
    low, high = ci
    if not np.isfinite(low) or not np.isfinite(high):
        return "NA"
    return f"{low:.10g} to {high:.10g}"


def normalize_label_token(text: str) -> str:
    token = re.sub(r"[_\-]+", " ", str(text).strip())
    token = re.sub(r"\s+", " ", token)
    return token


def first_y_axis_label(y_names: Sequence[str]) -> str:
    if not y_names:
        return "Y"

    label = normalize_label_token(y_names[0])
    label = re.sub(r"(?i)(?:[ _-]*rep(?:licate)?[ _-]*\d+|[ _-]*\d+)$", "", label).strip()
    label = re.sub(r"\s+", " ", label)
    return label or str(y_names[0])


def infer_x_column(df: pd.DataFrame, xcol: Optional[str]) -> str:
    cols = list(df.columns)
    if xcol is not None:
        if xcol not in cols:
            raise ValueError(f"Column '{xcol}' not found in CSV.")
        return xcol

    lower_map = {c.lower(): c for c in cols}
    for candidate in [
        "x",
        "log concentration",
        "log_concentration",
        "logconc",
        "logconc.",
        "log concentration (m)",
        "concentration",
        "conc",
    ]:
        if candidate in lower_map:
            return lower_map[candidate]

    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        raise ValueError("Could not identify an x column. Provide --xcol.")
    return numeric_cols[0]


def infer_y_columns(df: pd.DataFrame, xcol: str, ycol: Optional[str], ycols: Optional[Sequence[str]]) -> List[str]:
    cols = list(df.columns)

    if ycol and ycols:
        raise ValueError("Use either --ycol or --ycols, not both.")

    if ycol is not None:
        if ycol not in cols:
            raise ValueError(f"Column '{ycol}' not found in CSV.")
        if ycol == xcol:
            raise ValueError("The y column cannot be the same as the x column.")
        return [ycol]

    if ycols is not None and len(ycols) > 0:
        selected: List[str] = []
        for col in ycols:
            if col not in cols:
                raise ValueError(f"Column '{col}' not found in CSV.")
            if col == xcol:
                raise ValueError("A y column cannot be the same as the x column.")
            selected.append(col)
        if not selected:
            raise ValueError("No y columns were selected.")
        return selected

    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and c != xcol]
    if numeric_cols:
        return numeric_cols

    remaining = [c for c in cols if c != xcol]
    if len(remaining) == 1:
        return remaining

    raise ValueError("Could not identify y columns. Provide --ycol or --ycols.")


def initial_guess(x: np.ndarray, y: np.ndarray) -> List[float]:
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]

    if ys[-1] <= ys[0]:
        top_guess = float(np.nanmax(y))
        bottom_guess = float(np.nanmin(y))
    else:
        top_guess = float(np.nanmin(y))
        bottom_guess = float(np.nanmax(y))

    log_ic50_guess = float(np.nanmedian(x))
    hill_guess = 1.0

    if not np.allclose(y, y[0]):
        dy = ys[-1] - ys[0]
        if dy > 0 and top_guess > bottom_guess:
            hill_guess = -1.0
        elif dy < 0 and top_guess < bottom_guess:
            hill_guess = -1.0

    return [top_guess, bottom_guess, log_ic50_guess, hill_guess]


def default_bounds(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y_min = float(np.nanmin(y))
    y_max = float(np.nanmax(y))
    x_min = float(np.nanmin(x))
    x_max = float(np.nanmax(x))

    y_span = max(y_max - y_min, 1.0)
    x_span = max(x_max - x_min, 1.0)

    lower = np.array([
        y_min - 10.0 * y_span,
        y_min - 10.0 * y_span,
        x_min - 10.0 * x_span - 5.0,
        -20.0,
    ], dtype=float)
    upper = np.array([
        y_max + 10.0 * y_span,
        y_max + 10.0 * y_span,
        x_max + 10.0 * x_span + 5.0,
        20.0,
    ], dtype=float)
    return lower, upper


def fit_4pl(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p0 = initial_guess(x, y)
    lower, upper = default_bounds(x, y)

    popt, pcov = curve_fit(
        four_pl,
        x,
        y,
        p0=p0,
        bounds=(lower, upper),
        maxfev=100000,
    )

    y_fit = four_pl(x, *popt)
    residuals = y - y_fit
    return popt, pcov, y_fit, residuals


def profiled_rss(
    param_index: int,
    fixed_value: float,
    x: np.ndarray,
    y: np.ndarray,
    best_params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    start_free: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    free_idx = [i for i in range(len(best_params)) if i != param_index]

    def assemble(free_params: Sequence[float]) -> np.ndarray:
        params = np.array(best_params, dtype=float)
        params[param_index] = fixed_value
        for src_i, param_i in enumerate(free_idx):
            params[param_i] = free_params[src_i]
        return params

    def residual_func(free_params: Sequence[float]) -> np.ndarray:
        params = assemble(free_params)
        return y - four_pl(x, *params)

    if start_free is None:
        start_free = best_params[free_idx]
    start_free = np.asarray(start_free, dtype=float)

    free_lower = lower[free_idx]
    free_upper = upper[free_idx]
    start_free = np.clip(start_free, free_lower + 1e-12, free_upper - 1e-12)

    result = least_squares(
        residual_func,
        x0=start_free,
        bounds=(free_lower, free_upper),
        max_nfev=20000,
    )
    params = assemble(result.x)
    rss = float(np.sum((y - four_pl(x, *params)) ** 2))
    return rss, params


def profile_likelihood_ci(
    x: np.ndarray,
    y: np.ndarray,
    best_params: np.ndarray,
    rss_best: float,
    dof: int,
) -> Dict[str, Tuple[float, float]]:
    lower, upper = default_bounds(x, y)
    if dof <= 0:
        return {name: (math.nan, math.nan) for name in PARAM_NAMES}

    fcrit = float(f.ppf(0.95, 1, dof))
    rss_threshold = rss_best * (1.0 + fcrit / dof)

    x_span = max(float(np.nanmax(x) - np.nanmin(x)), 1.0)
    y_span = max(float(np.nanmax(y) - np.nanmin(y)), 1.0)
    scales = np.array([
        max(y_span * 0.1, abs(best_params[0]) * 0.05, 1e-3),
        max(y_span * 0.1, abs(best_params[1]) * 0.05, 1e-3),
        max(x_span * 0.1, abs(best_params[2]) * 0.05, 1e-3),
        max(0.1, abs(best_params[3]) * 0.1, 1e-3),
    ], dtype=float)

    ci: Dict[str, Tuple[float, float]] = {}

    def solve_side(param_index: int, direction: float) -> float:
        best_val = float(best_params[param_index])
        step = scales[param_index]
        current_start = best_params.copy()

        def objective(v: float) -> float:
            nonlocal current_start
            rss, params = profiled_rss(
                param_index,
                v,
                x,
                y,
                best_params,
                lower,
                upper,
                start_free=current_start[[i for i in range(4) if i != param_index]],
            )
            current_start = params
            return rss - rss_threshold

        prev_v = best_val
        prev_g = objective(prev_v)
        if prev_g > 1e-12:
            return math.nan

        bound_limit = upper[param_index] if direction > 0 else lower[param_index]
        while True:
            candidate = prev_v + direction * step
            candidate = min(candidate, bound_limit) if direction > 0 else max(candidate, bound_limit)
            if np.isclose(candidate, prev_v):
                return math.nan
            g = objective(candidate)
            if g >= 0:
                try:
                    root = brentq(lambda v: objective(v), prev_v, candidate, maxiter=100)
                    return float(root)
                except ValueError:
                    return float(candidate)
            prev_v = candidate
            prev_g = g
            step *= 1.6
            if (direction > 0 and prev_v >= bound_limit) or (direction < 0 and prev_v <= bound_limit):
                break
        return math.nan

    for i, name in enumerate(PARAM_NAMES):
        low = solve_side(i, -1.0)
        high = solve_side(i, +1.0)
        ci[name] = (low, high)

    return ci


def goodness_of_fit(y: np.ndarray, y_fit: np.ndarray, residuals: np.ndarray, num_params: int = 4) -> Dict[str, float]:
    n = len(y)
    dof = n - num_params
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan
    syx = math.sqrt(ss_res / dof) if dof > 0 else math.nan
    return {
        "Degrees of Freedom": float(dof),
        "R squared": r_squared,
        "Sum of Squares": ss_res,
        "Sy.x": syx,
    }


def write_report(
    out_path: Path,
    params: np.ndarray,
    ci: Dict[str, Tuple[float, float]],
    gof: Dict[str, float],
) -> None:
    top, bottom, log_ic50, hill_slope = params
    ic50 = 10.0 ** log_ic50
    log_ic50_ci = ci["LogIC50"]
    ic50_ci = (
        10.0 ** log_ic50_ci[0] if np.isfinite(log_ic50_ci[0]) else math.nan,
        10.0 ** log_ic50_ci[1] if np.isfinite(log_ic50_ci[1]) else math.nan,
    )
    span = top - bottom

    lines = [
        "Best-fit values",
        f"     Top\t{format_value(top)}",
        f"     Bottom\t{format_value(bottom)}",
        f"     LogIC50\t{format_value(log_ic50)}",
        f"     HillSlope\t{format_value(hill_slope)}",
        f"     IC50\t{format_value(ic50)}",
        f"     Span\t{format_value(span)}",
        "",
        "95% CI (profile likelihood)",
        f"     Top\t{format_ci(ci['Top'])}",
        f"     Bottom\t{format_ci(ci['Bottom'])}",
        f"     LogIC50\t{format_ci(ci['LogIC50'])}",
        f"     HillSlope\t{format_ci(ci['HillSlope'])}",
        f"     IC50\t{format_ci(ic50_ci)}",
        "",
        "Goodness of Fit",
        f"     Degrees of Freedom\t{format_value(gof['Degrees of Freedom'])}",
        f"     R squared\t{format_value(gof['R squared'])}",
        f"     Sum of Squares\t{format_value(gof['Sum of Squares'])}",
        f"     Sy.x\t{format_value(gof['Sy.x'])}",
        "",
        "Notes",
        "     The fit uses all valid replicate values as individual observations.",
        "     The 95% CI values are computed by profiling one parameter at a time",
        "     and re-optimizing the remaining parameters until the profile F-test",
        "     threshold is reached.",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def choose_errorbar_yerr(y_sd: np.ndarray) -> np.ndarray:
    if np.all(np.isnan(y_sd)):
        return np.zeros_like(y_sd, dtype=float)
    return np.nan_to_num(y_sd, nan=0.0)


def save_plot(
    x_plot: np.ndarray,
    y_mean: np.ndarray,
    y_sd: np.ndarray,
    params: np.ndarray,
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    x_line = np.linspace(float(np.min(x_plot)), float(np.max(x_plot)), 1000)
    y_line = four_pl(x_line, *params)

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        x_plot,
        y_mean,
        yerr=choose_errorbar_yerr(y_sd),
        fmt="o",
        capsize=3,
        label="Mean ± SD",
    )
    plt.plot(x_line, y_line, label="4PL fit")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def prepare_data(
    csv_path: Path,
    xcol: Optional[str],
    ycol: Optional[str],
    ycols: Optional[Sequence[str]],
) -> PreparedData:
    df = pd.read_csv(csv_path)
    x_name = infer_x_column(df, xcol)
    y_names = infer_y_columns(df, x_name, ycol, ycols)

    work = df[[x_name] + y_names].copy()
    work[x_name] = pd.to_numeric(work[x_name], errors="coerce")
    for col in y_names:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=[x_name])
    if work.empty:
        raise ValueError("No valid x values were found after reading the CSV.")

    summary = work.copy()
    summary["Mean"] = summary[y_names].mean(axis=1, skipna=True)
    if len(y_names) > 1:
        summary["SD"] = summary[y_names].std(axis=1, ddof=1, skipna=True)
    else:
        summary["SD"] = np.nan
    summary["N"] = summary[y_names].notna().sum(axis=1).astype(int)

    summary = summary.dropna(subset=["Mean"])
    if len(summary) < 5:
        raise ValueError("Need at least 5 valid x rows with usable y values for a 4-parameter fit.")

    long_df = summary[[x_name] + y_names].melt(
        id_vars=[x_name],
        value_vars=y_names,
        var_name="Replicate",
        value_name="Y",
    ).dropna(subset=["Y"])

    if len(long_df) < 5:
        raise ValueError("Need at least 5 valid x,y observations for a 4-parameter fit.")

    x_fit = long_df[x_name].to_numpy(dtype=float)
    y_fit = long_df["Y"].to_numpy(dtype=float)
    x_plot = summary[x_name].to_numpy(dtype=float)
    y_mean = summary["Mean"].to_numpy(dtype=float)
    y_sd = summary["SD"].to_numpy(dtype=float)
    n_reps = summary["N"].to_numpy(dtype=int)

    y_label = first_y_axis_label(y_names)

    ordered_cols = [x_name, "Mean", "SD", "N"] + y_names
    summary_df = summary[ordered_cols].copy()

    return PreparedData(
        x_fit=x_fit,
        y_fit=y_fit,
        x_plot=x_plot,
        y_mean=y_mean,
        y_sd=y_sd,
        n_reps=n_reps,
        summary_df=summary_df,
        x_label=x_name,
        y_label=y_label,
        x_name=x_name,
        y_names=list(y_names),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit CSV data to a 4-parameter logistic curve.")
    parser.add_argument("csv_file", type=Path, help="Input CSV file containing x and y data")
    parser.add_argument("--xcol", type=str, default=None, help="Column name for x values (log concentration)")
    parser.add_argument("--ycol", type=str, default=None, help="Single y column name")
    parser.add_argument(
        "--ycols",
        nargs="+",
        default=None,
        help="One or more y columns to use as replicates. If omitted, all numeric columns except x are used.",
    )
    parser.add_argument(
        "--outprefix",
        type=str,
        default=None,
        help="Prefix for output files. Defaults to the input filename stem.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="4-parameter logistic fit",
        help="Plot title",
    )
    parser.add_argument(
        "--xlabel",
        type=str,
        default=None,
        help="Override the x-axis label. Defaults to the selected x column header.",
    )
    parser.add_argument(
        "--ylabel",
        type=str,
        default=None,
        help="Override the y-axis label. Defaults to the first selected y column header.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    csv_path: Path = args.csv_file
    if not csv_path.exists():
        print(f"Error: file not found: {csv_path}", file=sys.stderr)
        return 1

    outprefix = args.outprefix or csv_path.stem
    outdir = csv_path.parent
    plot_path = outdir / f"{outprefix}_4pl_fit.png"
    report_path = outdir / f"{outprefix}_4pl_fit_report.txt"
    summary_csv_path = outdir / f"{outprefix}_replicate_summary.csv"

    try:
        prepared = prepare_data(csv_path, args.xcol, args.ycol, args.ycols)
        params, _pcov, y_fit, residuals = fit_4pl(prepared.x_fit, prepared.y_fit)
        gof = goodness_of_fit(prepared.y_fit, y_fit, residuals, num_params=4)
        rss = float(np.sum(residuals ** 2))
        ci = profile_likelihood_ci(prepared.x_fit, prepared.y_fit, params, rss_best=rss, dof=int(gof["Degrees of Freedom"]))

        prepared.summary_df.to_csv(summary_csv_path, index=False)
        write_report(report_path, params, ci, gof)
        save_plot(
            prepared.x_plot,
            prepared.y_mean,
            prepared.y_sd,
            params,
            plot_path,
            args.title,
            args.xlabel or prepared.x_label,
            args.ylabel or prepared.y_label,
        )

        print(f"Input file:        {csv_path}")
        print(f"X column:          {prepared.x_name}")
        print(f"Y column(s):       {', '.join(prepared.y_names)}")
        print(f"Summary CSV saved: {summary_csv_path}")
        print(f"Plot saved:        {plot_path}")
        print(f"Report saved:      {report_path}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
