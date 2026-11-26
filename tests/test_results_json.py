"""Unit tests for results JSON assembly and persistence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from config import Config
from results import (
    assemble_simulation_result,
    make_results_envelope,
    write_results_json,
)


def _base_config(**overrides) -> Config:
    data = {
        "scenario": "results_json_test",
        "initial_balance": 500_000.0,
        "monthly_contribution": 0.0,
        "contribution_growth_rate_annual": 0.0,
        "monthly_expenses": 2_000.0,
        "current_age": 40.0,
        "retirement_years": 10,
        "allocation_inv1_pct": 0.6,
        "inv1_returns_mean": 0.08,
        "inv1_returns_volatility": 0.15,
        "inv1_annual_tax_on_gains_rate": 0.0,
        "inv1_realized_gains_tax_rate": 0.0,
        "inv1_use_realized_gains_tax_system": False,
        "inv2_premium_over_inflation_mean": 0.02,
        "inv2_premium_over_inflation_volatility": 0.01,
        "inv2_annual_tax_on_gains_rate": 0.0,
        "inv2_realized_gains_tax_rate": 0.0,
        "inv2_use_realized_gains_tax_system": False,
        "inflation_rate_mean": 0.03,
        "inflation_rate_volatility": 0.01,
        "equity_inflation_correlation": 0.0,
        "num_simulations_main": 20,
        "num_simulations_search": 10,
        "target_probability": 80.0,
        "starting_working_months_search": 0,
        "seed": 42,
        "num_processes": 1,
        "other_income_streams": [],
    }
    data.update(overrides)
    return Config(**data)


def _summary_df(n: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Start Balance": [100_000.0 + 1000 * i for i in range(n)],
            "Final Balance": [80_000.0 + 500 * i for i in range(n)],
            "Success": [i % 3 != 0 for i in range(n)],
            "YearsToRuin": [
                float("nan") if i % 3 != 0 else float(i + 1) for i in range(n)
            ],
            "First Year Gross Withdrawal": [4000.0] * n,
            "First Year Real Gross Withdrawal": [3900.0] * n,
            "Inflation At Retirement": [1.1] * n,
        }
    )


def test_assemble_and_write_results_json_roundtrip(tmp_path: Path):
    config = _base_config()
    summary = _summary_df()
    search_curve = [
        {"working_months": 12, "working_years": 1.0, "probability": 70.0},
        {"working_months": 24, "working_years": 2.0, "probability": 85.0},
        {"working_months": 24, "working_years": 2.0, "probability": 86.0},
    ]
    result = assemble_simulation_result(
        config=config,
        required_w_months=24,
        summary_df=summary,
        search_curve=search_curve,
        seed=42,
    )

    assert result["scenario"] == "results_json_test"
    assert result["seed"] == 42
    assert "summary" in result
    for key in (
        "required_working_months",
        "success_probability",
        "target_probability",
        "median_start_balance",
        "swr",
        "final_balance_percentiles",
    ):
        assert key in result["summary"]
    assert result["summary"]["required_working_months"] == 24
    assert result["summary"]["success_ci_low"] <= result["summary"]["success_probability"]
    assert result["summary"]["success_ci_high"] >= result["summary"]["success_probability"]
    assert isinstance(result["warnings"], list)
    assert result["search_curve"]["selected_working_months"] == 24
    assert len(result["search_curve"]["points"]) == 2
    assert result["search_curve"]["points"][-1]["probability"] == 86.0

    envelope = make_results_envelope(result, config, seed=42)
    assert envelope["generated_at"]
    assert envelope["seed"] == 42
    assert envelope["config"]["scenario"] == "results_json_test"
    assert "Nickname" not in envelope["config"]
    assert "seed" in envelope
    # seed appears once at top-level only
    assert list(envelope.keys()).count("seed") == 1

    out = tmp_path / "ret_proj_results_json_test_RESULTS.json"
    write_results_json(str(out), envelope)

    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["seed"] == 42
    assert loaded["summary"]["success_probability"] == result["summary"][
        "success_probability"
    ]
    assert loaded["config"]["seed"] == 42
    assert len(loaded["histogram"]["final_balances"]) == len(summary)

    # No NaN/Inf survived into the written JSON payload.
    def _assert_finite(obj):
        if isinstance(obj, float):
            assert math.isfinite(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                _assert_finite(v)
        elif isinstance(obj, list):
            for v in obj:
                _assert_finite(v)

    _assert_finite(loaded)


def test_assemble_rejects_empty_summary():
    config = _base_config()
    with pytest.raises(ValueError, match="yielded no results"):
        assemble_simulation_result(
            config=config,
            required_w_months=0,
            summary_df=pd.DataFrame(),
        )
