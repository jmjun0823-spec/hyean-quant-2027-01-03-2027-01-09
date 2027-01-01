from pathlib import Path
import pandas as pd

OUT = Path("outputs")


def test_required_csv_and_charts_exist():
    required_files = [
        "official_2026_export_snapshot.csv",
        "official_memory_divergence_snapshot.csv",
        "empirical_market_panel.csv",
        "empirical_regime_returns.csv",
        "empirical_fx_1330_regime.csv",
        "empirical_macro_correlations.csv",
        "empirical_lead_lag.csv",
        "empirical_january_opening.csv",
        "backtest_summary.csv",
        "stress_memory_export_scenarios.csv",
        "stress_jan8_three_scenarios.csv",
        "mc_double_event_paths.csv",
        "all_claims_audit.csv",
        "verification_report.md",
        "chart_1_export_and_memory_divergence.png",
        "chart_2_empirical_sox_fx_regime.png",
        "chart_3_memory_export_and_event_stress.png",
        "chart_4_empirical_strategy_backtest.png",
        "chart_5_january_effect_and_fred_macro.png",
        "chart_6_jan8_scenarios_and_fx1330.png",
    ]
    for fname in required_files:
        fpath = OUT / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty: {fname}"


def test_claims_audit_and_backtest_schema():
    audit = pd.read_csv(OUT / "all_claims_audit.csv")
    assert len(audit) == 22
    assert list(audit.columns) == ["claim_id", "section", "claim", "key_metric", "evidence_type", "status"]
    assert audit["key_metric"].isna().sum() == 0

    bt = pd.read_csv(OUT / "backtest_summary.csv")
    assert list(bt.columns) == [
        "strategy",
        "cagr_pct",
        "annual_vol_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "calmar_ratio",
    ]


def test_stress_scenarios_and_mc_math():
    st = pd.read_csv(OUT / "stress_memory_export_scenarios.csv")
    row_30 = st[st["price_shock_pct"] == -30.0].iloc[0]
    assert abs(row_30["monthly_semi_export_usd_bn"] - 49.24) < 0.05

    jan8 = pd.read_csv(OUT / "stress_jan8_three_scenarios.csv")
    assert len(jan8) == 3

    mc = pd.read_csv(OUT / "mc_double_event_paths.csv")
    assert len(mc) == 2000
    assert mc["outperformance_pct_p"].isna().sum() == 0
