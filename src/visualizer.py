from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY = "#1B365D"
BLUE = "#2B6CB0"
SKY = "#5DADE2"
ORANGE = "#D96B27"
RED = "#C0392B"
TEAL = "#008B6B"
SLATE = "#5D6D7E"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "grid.linestyle": "--",
        "grid.alpha": 0.45,
    }
)


def plot_chart_1_export_and_memory(snapshots: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)

    exp = snapshots["exports_2026"]
    labels_a = [
        "Dec Semi\n(49.8% Share)",
        "Dec Trade\nSurplus",
        "Dec Total\nExport",
        "2026 Trade\nSurplus",
        "2026 Annual\nExport",
    ]
    vals_a = [
        exp["dec_semi_export_usd_bn"],
        exp["dec_trade_surplus_usd_bn"],
        exp["dec_export_usd_bn"],
        exp["annual_trade_surplus_usd_bn"],
        exp["annual_export_usd_bn"],
    ]
    bars_a = ax1.bar(labels_a, vals_a, color=[RED, ORANGE, BLUE, SLATE, NAVY], edgecolor="black", linewidth=0.8)
    ax1.set_title("Chart 1A: 2026 KR Record Exports & Semi Concentration ($B)", fontweight="bold")
    ax1.set_ylabel("USD Billion ($B)")
    ax1.set_ylim(0, max(vals_a) * 1.18)
    ax1.grid(axis="y")
    for b, v in zip(bars_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 22, f"${v:,.1f}B", ha="center", fontweight="bold", fontsize=9)
    ax1.set_xlabel("Dec Semi +256.8% YoY vs Non-Semi +23.0% | Annual Export +43.7% YoY", fontsize=8.5, color="#555555")

    mem = snapshots["memory_and_industry"]
    labels_b = [
        "DDR4 16Gb\n(Dec MoM)",
        "NAND 128Gb\n(Dec MoM)",
        "Semi Prod.\n(Nov MoM)",
        "Semi Ship.\n(Nov YoY)",
        "LPDDR5X\n(27Q1 Est)",
        "LPDDR4X\n(27Q1 Est)",
        "Semi Inv.\n(Nov YoY)",
    ]
    vals_b = [
        mem["ddr4_16gb_mom_pct"],
        mem["nand_128gb_mom_pct"],
        mem["semi_production_nov_mom_pct"],
        mem["semi_shipment_nov_yoy_pct"],
        mem["lpddr5x_2027q1_qoq_pct"],
        mem["lpddr4x_2027q1_qoq_pct"],
        mem["semi_inventory_nov_yoy_pct"],
    ]
    colors_b = [RED if v < 0 else (ORANGE if i == 6 else BLUE) for i, v in enumerate(vals_b)]
    bars_b = ax2.bar(labels_b, vals_b, color=colors_b, edgecolor="black", linewidth=0.8, width=0.68)
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.set_title("Chart 1B: Memory Price Drop vs Inventory & Mobile Divergence (%)", fontweight="bold")
    ax2.set_ylabel("Change (%)")
    ax2.set_ylim(-52, 48)
    ax2.tick_params(axis="x", labelsize=8.3)
    ax2.grid(axis="y")
    for b, v in zip(bars_b, vals_b):
        offset = 2.0 if v >= 0 else -4.5
        ax2.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax2.set_xlabel("Legacy DDR4 (USD 67 -> 40) drops while Mobile DRAM tightens & CXMT doubles (5% -> 10%)", fontsize=8.3, color="#555555")

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_2_empirical_regime_and_lag(regime_df: pd.DataFrame, lag_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)

    x = np.arange(len(regime_df))
    w = 0.35
    b1 = ax1.bar(x - w / 2, regime_df["normal_ann_ret_pct"], w, label="Normal (SOX Up / Stable FX)", color=NAVY, edgecolor="black")
    b2 = ax1.bar(x + w / 2, regime_df["stress_ann_ret_pct"], w, label="Stress (SOX Down & Strong USD)", color=ORANGE, edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_df["asset"])
    kp_p = regime_df.loc[regime_df["asset"] == "KOSPI", "p_hac"].values[0]
    ax1.set_title(f"Chart 2A: SOX & FX Regime Returns (2006-2026, KOSPI HAC p={kp_p:.3f})", fontweight="bold")
    ax1.set_ylabel("Annualized Mean Return (%)")

    y_min = min(regime_df["stress_ann_ret_pct"].min(), 0) * 1.18
    y_max = max(regime_df["normal_ann_ret_pct"].max(), 0) * 1.32
    ax1.set_ylim(y_min, y_max)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            offset = 1.5 if v >= 0 else -4.2
            ax1.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.1f}%", ha="center", fontweight="bold", fontsize=8.5)

    sox_lag = lag_df.sort_values("horizon_days")
    x2 = np.arange(len(sox_lag))
    b3 = ax2.bar(x2 - w / 2, sox_lag["kospi_corr"], w, label="SOX 5D Chg vs Fwd KOSPI", color=NAVY, edgecolor="black")
    b4 = ax2.bar(x2 + w / 2, sox_lag["kosdaq_corr"], w, label="SOX 5D Chg vs Fwd KOSDAQ", color=ORANGE, edgecolor="black")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"+{h}D" for h in sox_lag["horizon_days"]])
    ax2.set_title("Chart 2B: SOX 5D Lead-Lag Correlation with KR Equities (2006-2026)", fontweight="bold")
    ax2.set_ylabel("Pearson Correlation (r)")
    ax2.set_ylim(min(0, sox_lag[["kospi_corr", "kosdaq_corr"]].min().min() - 0.02), sox_lag[["kospi_corr", "kosdaq_corr"]].max().max() * 1.18)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.5)
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + (0.005 if v >= 0 else -0.012), f"{v:+.3f}", ha="center", fontweight="bold", fontsize=8.5)
    ax2.set_xlabel("Note: +1D includes US-to-KR timezone lag; HAC p-values reported in CSV", fontsize=8.5, color="#555555")

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_3_stress_scenarios(export_stress_df: pd.DataFrame, mc_paths_df: pd.DataFrame, mc_summary: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)

    x = np.arange(len(export_stress_df))
    bars = ax1.bar(x, export_stress_df["annualized_total_export_usd_bn"], color=[NAVY, BLUE, ORANGE, RED], edgecolor="black", linewidth=0.8)
    ax1.axhline(1000.0, color=RED, linestyle="--", linewidth=1.4, label="USD 1 Trillion (1,000B) Threshold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{r['scenario']}\n(Semi ${r['monthly_semi_export_usd_bn']:.1f}B/m)" for _, r in export_stress_df.iterrows()],
        fontsize=8.5,
    )
    ax1.set_title("Chart 3A: [Stress Test] Memory Price Shock vs USD 1T Annual Export", fontweight="bold")
    ax1.set_ylabel("Annualized Total Export ($B)")
    ax1.set_ylim(0, export_stress_df["annualized_total_export_usd_bn"].max() * 1.20)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5)
    for b, v in zip(bars, export_stress_df["annualized_total_export_usd_bn"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 25, f"${v:,.1f}B", ha="center", fontweight="bold", fontsize=9)

    outperf = mc_paths_df["outperformance_pct_p"]
    ax2.hist(outperf, bins=38, color=SKY, edgecolor="black", linewidth=0.7)
    ax2.axvline(0, color="black", linewidth=1.0)
    mean_v = mc_summary["mean_outperf_pp"]
    win_v = mc_summary["win_rate_pct"]
    ax2.axvline(mean_v, color=RED, linestyle="--", linewidth=2.0, label=f"Mean: {mean_v:+.2f}%p (Win: {win_v:.1f}%)")
    ax2.set_title("Chart 3B: [Stress Test] Jan 8 Event Defense Outperf. (2,000 Paths)", fontweight="bold")
    ax2.set_xlabel("Staged Defense minus 100% Chasing (%p)")
    ax2.set_ylabel("Frequency")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=9)

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_4_strategy_backtest(bt_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.0), dpi=180)
    y = np.arange(len(bt_df))
    bars = ax.barh(y, bt_df["sharpe_ratio"], color=[RED, ORANGE, SLATE, BLUE, TEAL], edgecolor="black", height=0.55)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(bt_df["strategy"], fontweight="bold", fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(min(-0.05, bt_df["sharpe_ratio"].min() - 0.1), max(1.05, bt_df["sharpe_ratio"].max() + 0.55))
    ax.set_xlabel("Annualized Sharpe Ratio (Empirical 2006-2026, shift(1), excl. fees & taxes)", fontweight="bold")
    ax.set_title("Chart 4: Empirical 5-Strategy Backtest Comparison (No Look-Ahead Bias)", fontweight="bold")
    ax.grid(axis="x")

    for b, (_, row) in zip(bars, bt_df.iterrows()):
        w = b.get_width()
        label = f"Sharpe {row['sharpe_ratio']:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%"
        ax.text(max(w, 0) + 0.025, b.get_y() + b.get_height() / 2, label, va="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_5_jan_effect_and_macro(jan_df: pd.DataFrame, panel: pd.DataFrame, fred_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)

    colors = [TEAL if v >= 0 else RED for v in jan_df["kq_minus_kp_pp"]]
    ax1.bar(jan_df["year"], jan_df["kq_minus_kp_pp"], color=colors, edgecolor="black", linewidth=0.7)
    ax1.axhline(0, color="black", linewidth=1.0)
    mean_sp = jan_df["kq_minus_kp_pp"].mean()
    ax1.axhline(mean_sp, color=NAVY, linestyle="--", linewidth=1.4, label=f"21Y Mean: {mean_sp:+.2f}%p")
    ax1.set_title("Chart 5A: Jan 1st Week KOSDAQ vs KOSPI Spread (2006-2026)", fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("KOSDAQ - KOSPI 5D Return (%p)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=9)

    recent = panel.loc["2022-01-01":]
    ax2.plot(recent.index, recent["usdkrw"], color=RED, linewidth=1.4, label="USD/KRW (Left)")
    ax2.axhline(1330.0, color=RED, linestyle=":", linewidth=1.1, label="1,330 KRW Watch Line")
    ax2.set_ylabel("USD/KRW", color=RED, fontweight="bold")
    ax2.set_title("Chart 5B: Real Macro Backdrop — USD/KRW & US 10Y Yield (2022-2026)", fontweight="bold")
    ax2.grid(True)

    ax2_r = ax2.twinx()
    if not fred_df.empty and "dgs10" in fred_df.columns:
        fred_recent = fred_df.loc["2022-01-01":, "dgs10"].dropna()
        ax2_r.plot(fred_recent.index, fred_recent, color=NAVY, linewidth=1.2, alpha=0.85, label="FRED US 10Y (Right)")
    elif "us10y" in recent.columns:
        ax2_r.plot(recent.index, recent["us10y"], color=NAVY, linewidth=1.2, alpha=0.85, label="US 10Y Yield (Right)")
    ax2_r.set_ylabel("US 10Y Yield (%)", color=NAVY, fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_chart_6_jan8_scenarios_and_fx1330(jan8_df: pd.DataFrame, fx_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=180)

    x = np.arange(len(jan8_df))
    w = 0.26
    ax1.bar(x - w, jan8_df["kospi_ret_pct"], w, label="KOSPI (%)", color=NAVY, edgecolor="black")
    ax1.bar(x, jan8_df["kosdaq_ret_pct"], w, label="KOSDAQ (%)", color=ORANGE, edgecolor="black")
    ax1.bar(x + w, jan8_df["hyean_defense_ret_pct"], w, label="Hyean Defense (%)", color=TEAL, edgecolor="black")
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["S1: Bull\n(Beat+Soft NFP)", "S2: Base\n(CES Rotation)", "S3: Bear\n(5,100 Test)"], fontsize=9)
    ax1.set_title("Chart 6A: [Stress Test] Jan 8 Three Scenarios", fontweight="bold")
    ax1.set_ylabel("Modeled Event Return (%)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", fontsize=8.5)

    x2 = np.arange(len(fx_df))
    w2 = 0.35
    b1 = ax2.bar(x2 - w2 / 2, fx_df["below_1330_ann_pct"], w2, label="USD/KRW < 1,330", color=BLUE, edgecolor="black")
    b2 = ax2.bar(x2 + w2 / 2, fx_df["above_1330_ann_pct"], w2, label="USD/KRW >= 1,330", color=RED, edgecolor="black")
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(fx_df["asset"])
    ax2.set_title("Chart 6B: Empirical Returns by USD/KRW 1,330 Line (2006-2026)", fontweight="bold")
    ax2.set_ylabel("Annualized Mean Return (%)")
    max_v = max(fx_df["below_1330_ann_pct"].max(), fx_df["above_1330_ann_pct"].max())
    ax2.set_ylim(0, max_v * 1.22)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=8.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:+.1f}%", ha="center", fontweight="bold", fontsize=8.5)

    plt.tight_layout(w_pad=3.0)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
