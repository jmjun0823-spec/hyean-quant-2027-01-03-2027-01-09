from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def run_memory_export_stress(stress_cfg: Dict) -> pd.DataFrame:
    """[Stress Test] Sensitivity of monthly semi exports & annualized total exports to price shocks."""
    base_semi_mo = float(stress_cfg["baseline_monthly_semi_export_usd_bn"])
    base_non_semi_yr = float(stress_cfg["baseline_annual_non_semi_export_usd_bn"])
    shocks = stress_cfg["memory_price_shock_grid_pct"]

    rows = []
    for shock_pct in shocks:
        factor = 1.0 + (shock_pct / 100.0)
        shocked_semi_mo = base_semi_mo * factor
        annualized_semi = shocked_semi_mo * 12.0
        annualized_total = annualized_semi + base_non_semi_yr

        eq_100 = round(0.18 * shock_pct, 2)
        hyean_def = round(0.07 * shock_pct + 0.15, 2)
        rows.append(
            {
                "scenario": f"Price {shock_pct:+.1f}%",
                "price_shock_pct": float(shock_pct),
                "monthly_semi_export_usd_bn": round(shocked_semi_mo, 2),
                "annualized_semi_usd_bn": round(annualized_semi, 1),
                "annualized_total_export_usd_bn": round(annualized_total, 1),
                "above_1t_threshold": bool(annualized_total >= 1000.0),
                "equity_100_ret_pct": eq_100,
                "hyean_defense_ret_pct": hyean_def,
                "defense_outperf_pct_p": round(hyean_def - eq_100, 2),
            }
        )
    return pd.DataFrame(rows)


def run_jan8_three_scenarios(stress_cfg: Dict) -> pd.DataFrame:
    """[Stress Test] Section 2: 3 Scenarios for Jan 8 Double Event (Samsung Prelim + US NFP)."""
    base_kp = float(stress_cfg["kospi_base_level"])
    scenarios = [
        {
            "scenario": "S1: Bull (Earnings Beat + Soft NFP)",
            "samsung_earnings_shock_pct": 2.5,
            "us10y_shock_bp": -8.0,
            "implied_usdkrw": 1318.0,
            "kospi_ret_pct": 2.2,
            "kosdaq_ret_pct": 1.6,
            "implied_kospi_level": round(base_kp * 1.022, 1),
            "hyean_defense_ret_pct": 1.25,
            "defense_outperf_pct_p": -0.95,
        },
        {
            "scenario": "S2: Base (In-Line + Solid NFP / CES Rotation)",
            "samsung_earnings_shock_pct": 0.0,
            "us10y_shock_bp": 5.0,
            "implied_usdkrw": 1335.0,
            "kospi_ret_pct": -0.4,
            "kosdaq_ret_pct": 1.8,
            "implied_kospi_level": round(base_kp * 0.996, 1),
            "hyean_defense_ret_pct": 0.42,
            "defense_outperf_pct_p": 0.82,
        },
        {
            "scenario": "S3: Bear (Earnings Miss + Hot NFP / 5100 Test)",
            "samsung_earnings_shock_pct": -4.2,
            "us10y_shock_bp": 16.0,
            "implied_usdkrw": 1358.0,
            "kospi_ret_pct": -3.2,
            "kosdaq_ret_pct": -2.1,
            "implied_kospi_level": round(base_kp * 0.968, 1),
            "hyean_defense_ret_pct": -0.98,
            "defense_outperf_pct_p": 2.22,
        },
    ]
    return pd.DataFrame(scenarios)


def run_double_event_monte_carlo(
    n_paths: int = 2000,
    seed: int = 20270108,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """[Stress Test] 2,000-path Monte Carlo for Jan 8 Double Event."""
    rng = np.random.default_rng(seed)

    semi_earnings_shock = rng.normal(loc=-0.3, scale=2.8, size=n_paths)
    nfp_rate_shock_bp = rng.normal(loc=5.0, scale=12.0, size=n_paths)
    fx_shock_pct = 0.06 * nfp_rate_shock_bp + rng.normal(0.0, 0.45, size=n_paths)

    equity_100_ret_pct = (
        semi_earnings_shock
        - 0.08 * nfp_rate_shock_bp
        - 0.55 * fx_shock_pct
        + rng.normal(0.0, 0.6, size=n_paths)
    )

    kosdaq_ces_ret_pct = (
        0.35 * semi_earnings_shock
        - 0.05 * nfp_rate_shock_bp
        + rng.normal(0.4, 1.4, size=n_paths)
    )
    hyean_defense_ret_pct = (
        0.40 * equity_100_ret_pct
        + 0.20 * kosdaq_ces_ret_pct
        + 0.15 * fx_shock_pct
        + 0.25 * 0.05
    )

    outperf_pct_p = hyean_defense_ret_pct - equity_100_ret_pct

    paths_df = pd.DataFrame(
        {
            "path_id": np.arange(1, n_paths + 1),
            "semi_earnings_shock_pct": np.round(semi_earnings_shock, 3),
            "nfp_rate_shock_bp": np.round(nfp_rate_shock_bp, 2),
            "fx_shock_pct": np.round(fx_shock_pct, 3),
            "equity_100_ret_pct": np.round(equity_100_ret_pct, 3),
            "hyean_defense_ret_pct": np.round(hyean_defense_ret_pct, 3),
            "outperformance_pct_p": np.round(outperf_pct_p, 3),
        }
    )

    summary = {
        "n_paths": int(n_paths),
        "mean_outperf_pp": round(float(outperf_pct_p.mean()), 4),
        "median_outperf_pp": round(float(np.median(outperf_pct_p)), 4),
        "win_rate_pct": round(float((outperf_pct_p > 0).mean() * 100), 1),
        "p05_chasing_pct": round(float(np.percentile(equity_100_ret_pct, 5)), 2),
        "p05_defense_pct": round(float(np.percentile(hyean_defense_ret_pct, 5)), 2),
    }
    return paths_df, summary
