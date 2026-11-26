"""Assemble and persist Monte Carlo simulation results as JSON."""

from __future__ import annotations

import datetime as _dt
import json
import math
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger

from config import Config, collect_config_warnings
from constants import MONTHS_PER_YEAR, SMALL_EPSILON
from simulation import (
    median_first_year_withdrawal_rate,
    retirement_age,
    stream_event_month_from_t0,
    stream_has_cashflow,
    stream_is_lump_sum,
    stream_marker_year_from_t0,
    stream_retirement_payment_window,
    trajectory_time_points,
    wilson_score_interval,
)


def safe_float(value: float) -> Optional[float]:
    """Convert NaN / Inf to None so JSON serialisation stays valid."""
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 2)


def dedupe_search_curve(points: List[dict]) -> List[dict]:
    """Keep latest probability for each working_months, sorted ascending."""
    by_months: Dict[int, dict] = {}
    for p in points:
        by_months[int(p["working_months"])] = p
    return [by_months[m] for m in sorted(by_months)]


def traj_payload(
    traj_pct_df, sample_paths, years: List[float]
) -> Optional[dict]:
    if traj_pct_df is None or traj_pct_df.empty:
        return None
    if len(years) != len(traj_pct_df):
        raise ValueError(
            "Trajectory time-point count does not match trajectory data "
            f"({len(years)} != {len(traj_pct_df)})."
        )
    pct_dict: Dict[str, List[float]] = {}
    for col in traj_pct_df.columns:
        pct_dict[f"p{round(col * 100)}"] = [
            round(float(v), 2) for v in traj_pct_df[col]
        ]
    return {
        "years": years,
        "percentiles": pct_dict,
        "sample_paths": (
            [[round(float(v), 2) for v in path] for path in sample_paths]
            if sample_paths
            else []
        ),
    }


def assemble_simulation_result(
    config: Config,
    required_w_months: int,
    summary_df: pd.DataFrame,
    traj_pct_df: Optional[pd.DataFrame] = None,
    sample_trajectories: Optional[List[List[float]]] = None,
    wr_pct_df: Optional[pd.DataFrame] = None,
    real_traj_pct_df: Optional[pd.DataFrame] = None,
    sample_real_trajectories: Optional[List[List[float]]] = None,
    wr_observation_counts: Optional[List[int]] = None,
    search_curve: Optional[List[dict]] = None,
    seed: Optional[int] = None,
) -> dict:
    """
    Build the plot/API result dict from already-computed simulation outputs.

    Does not re-run Monte Carlo. Returns the same shape as ``SimulationResponse``
    plus an optional top-level ``seed``.
    """
    if summary_df.empty:
        raise ValueError(f"Simulation for '{config.Nickname}' yielded no results.")

    successful_mask = (
        summary_df["Success"].astype(bool)
        if "Success" in summary_df.columns
        else summary_df["Final Balance"] > SMALL_EPSILON
    )
    n_paths = int(len(summary_df))
    n_success = int(successful_mask.sum())
    success_prob = (n_success / n_paths) * 100.0 if n_paths > 0 else 0.0
    ci_low, ci_high = wilson_score_interval(n_success, n_paths)
    successful = summary_df.loc[successful_mask, "Final Balance"]
    median_final = float(successful.median()) if not successful.empty else 0.0
    median_start = float(summary_df["Start Balance"].median())

    swr = median_first_year_withdrawal_rate(summary_df)

    pct_raw = summary_df["Final Balance"].quantile(
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
    balance_percentiles = {
        f"p{round(k * 100)}": round(max(0.0, float(v)), 2)
        for k, v in pct_raw.items()
    }

    trajectory_years = trajectory_time_points(
        required_w_months, config.retirement_years
    )
    trajectory_data = traj_payload(
        traj_pct_df, sample_trajectories, trajectory_years
    )
    trajectory_real_data = traj_payload(
        real_traj_pct_df, sample_real_trajectories, trajectory_years
    )

    retirement_year_index = required_w_months / MONTHS_PER_YEAR
    total_horizon_years = retirement_year_index + config.retirement_years
    required_working_years = round(required_w_months / MONTHS_PER_YEAR, 1)
    ret_age = retirement_age(config.current_age, required_w_months)
    warnings: List[str] = collect_config_warnings(config)
    reference_lines = [
        {"name": "Retirement Starts", "year": retirement_year_index}
    ]
    for stream in config.other_income_streams or []:
        if (
            stream_is_lump_sum(stream)
            and stream_has_cashflow(stream)
            and stream_event_month_from_t0(config.current_age, stream.start_at_age)
            is None
        ):
            msg = (
                f"Lump sum '{stream.name}' at age {stream.start_at_age:g} is in the past "
                f"(current age {config.current_age:g}) and was ignored."
            )
            logger.warning(msg)
            warnings.append(msg)
            continue
        if (
            not stream_is_lump_sum(stream)
            and stream_has_cashflow(stream)
            and stream_retirement_payment_window(
                config.current_age, required_w_months, stream
            )
            is None
        ):
            msg = (
                f"Income stream '{stream.name}' pays nothing: its {stream.duration_years}-year "
                f"term from age {stream.start_at_age:g} ends at age "
                f"{stream.start_at_age + stream.duration_years:g}, before retirement at age "
                f"{ret_age:.1f}."
            )
            logger.warning(msg)
            warnings.append(msg)
        start_yr = stream_marker_year_from_t0(
            config.current_age, required_w_months, stream
        )
        if start_yr is None:
            continue
        if start_yr > total_horizon_years + SMALL_EPSILON:
            msg = (
                f"Income stream '{stream.name}' starts at year {start_yr:.1f} "
                f"(beyond the {total_horizon_years:.1f}-year simulation horizon) "
                "and contributes no cashflow."
            )
            logger.warning(msg)
            warnings.append(msg)
            continue
        reference_lines.append(
            {
                "name": stream.name,
                "year": round(start_yr, 3),
            }
        )

    withdrawal_rate_data = None
    if wr_pct_df is not None and not wr_pct_df.empty:
        wr_years = [retirement_year_index + i for i in range(len(wr_pct_df))]
        wr_pct_dict: Dict[str, List[Optional[float]]] = {}
        for col in wr_pct_df.columns:
            series = []
            for v in wr_pct_df[col]:
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    series.append(None)
                else:
                    series.append(round(float(v), 3))
            wr_pct_dict[f"p{round(col * 100)}"] = series
        withdrawal_rate_data = {
            "years": wr_years,
            "percentiles": wr_pct_dict,
            "observation_counts": wr_observation_counts or [],
            "total_paths": n_paths,
        }

    search_curve_data = None
    if search_curve:
        search_curve_data = {
            "points": dedupe_search_curve(search_curve),
            "target_probability": config.target_probability,
            "selected_working_months": required_w_months,
        }

    ruin_histogram = None
    if "YearsToRuin" in summary_df.columns:
        failed = summary_df.loc[~successful_mask, "YearsToRuin"].dropna()
        # A zero means the path broke during accumulation (an unpayable annual tax
        # bill), so it has no "years into retirement" and must not be binned as
        # a first-retirement-year failure.
        retirement_failures = failed[failed > SMALL_EPSILON]
        ruin_histogram = {
            "years_to_ruin": [round(float(v), 3) for v in retirement_failures],
            "failure_count": int(len(failed)),
            "pre_retirement_failures": int(len(failed) - len(retirement_failures)),
            "total_paths": n_paths,
        }

    result: Dict[str, Any] = {
        "scenario": config.Nickname,
        "summary": {
            "required_working_months": required_w_months,
            "required_working_years": required_working_years,
            "working_period_is_estimate": bool(search_curve),
            "retirement_age": round(ret_age, 1),
            "success_probability": round(float(success_prob), 2),
            "success_ci_low": round(ci_low, 2),
            "success_ci_high": round(ci_high, 2),
            "target_probability": config.target_probability,
            "median_start_balance": round(median_start, 2),
            "median_final_balance_successful": round(median_final, 2),
            "swr": safe_float(swr),
            "final_balance_percentiles": balance_percentiles,
        },
        "trajectory": trajectory_data,
        "trajectory_real": trajectory_real_data,
        "withdrawal_rate": withdrawal_rate_data,
        "search_curve": search_curve_data,
        "ruin_histogram": ruin_histogram,
        "histogram": {
            "final_balances": [
                round(float(v), 2) for v in summary_df["Final Balance"]
            ],
            "start_balances": [
                round(float(v), 2) for v in summary_df["Start Balance"]
            ],
            "success_flags": [bool(v) for v in successful_mask],
        },
        "reference_lines": reference_lines,
        "warnings": warnings,
    }
    if seed is not None:
        result["seed"] = int(seed)
    return result


def make_results_envelope(
    result: dict,
    config: Config,
    seed: Optional[int] = None,
    generated_at: Optional[str] = None,
) -> dict:
    """Wrap API/plot result with metadata for a self-contained results file."""
    if generated_at is None:
        generated_at = _dt.datetime.now().isoformat(timespec="seconds")
    envelope_seed = seed if seed is not None else result.get("seed")
    body = {k: v for k, v in result.items() if k != "seed"}
    return {
        "generated_at": generated_at,
        "seed": envelope_seed,
        "config": config.model_dump(by_alias=True, mode="json"),
        **body,
    }


def write_results_json(path: str, envelope: dict) -> None:
    """Write a results envelope as pretty-printed JSON (rejects NaN/Inf)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(envelope, f, indent=2, allow_nan=False)
        f.write("\n")
    logger.info(f"Results JSON saved to {path}")
