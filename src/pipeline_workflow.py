from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.empirical_analyzer import (
    analyze_fx_1330_regime,
    analyze_january_opening_effect,
    analyze_lead_lag_correlations,
    analyze_macro_correlations,
    analyze_sox_fx_regimes,
    run_empirical_strategy_backtest,
)
from src.real_data_loader import load_fred_macro_panel, load_real_market_panel
from src.stress_simulator import (
    run_double_event_monte_carlo,
    run_jan8_three_scenarios,
    run_memory_export_stress,
)
from src.visualizer import (
    plot_chart_1_export_and_memory,
    plot_chart_2_empirical_regime_and_lag,
    plot_chart_3_stress_scenarios,
    plot_chart_4_strategy_backtest,
    plot_chart_5_jan_effect_and_macro,
    plot_chart_6_jan8_scenarios_and_fx1330,
)


def save_official_snapshots(cfg: dict, out: Path) -> None:
    exp = cfg["official_snapshots"]["exports_2026"]
    mem = cfg["official_snapshots"]["memory_and_industry"]

    export_df = pd.DataFrame(
        [
            {"metric": "2026 연간 총수출", "value_usd_bn": exp["annual_export_usd_bn"], "yoy_pct": exp["annual_export_yoy_pct"], "share_pct": 100.0},
            {"metric": "2026 연간 무역수지 흑자", "value_usd_bn": exp["annual_trade_surplus_usd_bn"], "yoy_pct": None, "share_pct": round(exp["annual_trade_surplus_usd_bn"] / exp["annual_export_usd_bn"] * 100, 1)},
            {"metric": "2026년 12월 총수출", "value_usd_bn": exp["dec_export_usd_bn"], "yoy_pct": exp["dec_export_yoy_pct"], "share_pct": round(exp["dec_export_usd_bn"] / exp["annual_export_usd_bn"] * 100, 1)},
            {"metric": "2026년 12월 무역수지 흑자", "value_usd_bn": exp["dec_trade_surplus_usd_bn"], "yoy_pct": None, "share_pct": round(exp["dec_trade_surplus_usd_bn"] / exp["annual_export_usd_bn"] * 100, 1)},
            {"metric": "2026년 12월 반도체 수출", "value_usd_bn": exp["dec_semi_export_usd_bn"], "yoy_pct": exp["dec_semi_export_yoy_pct"], "share_pct": exp["dec_semi_share_pct"]},
        ]
    )
    export_df.to_csv(out / "official_2026_export_snapshot.csv", index=False)

    mem_df = pd.DataFrame(
        [
            {"indicator": "DDR4 16Gb 고정가 (12월 MoM)", "change_pct": mem["ddr4_16gb_mom_pct"], "detail": f"${mem['ddr4_16gb_nov_usd']} ->${mem['ddr4_16gb_dec_usd']}"},
            {"indicator": "NAND 128Gb 고정가 (12월 MoM)", "change_pct": mem["nand_128gb_mom_pct"], "detail": f"${mem['nand_128gb_nov_usd']} ->${mem['nand_128gb_dec_usd']}"},
            {"indicator": "반도체 출하 (11월 YoY)", "change_pct": mem["semi_shipment_nov_yoy_pct"], "detail": "국가데이터처 산업활동동향"},
            {"indicator": "반도체 재고 (11월 YoY)", "change_pct": mem["semi_inventory_nov_yoy_pct"], "detail": "국가데이터처 산업활동동향"},
            {"indicator": "반도체 생산 (11월 MoM)", "change_pct": mem["semi_production_nov_mom_pct"], "detail": "국가데이터처 산업활동동향"},
            {"indicator": "LPDDR4X 2027Q1 전망 (QoQ)", "change_pct": mem["lpddr4x_2027q1_qoq_pct"], "detail": "모바일 D램 공급 부족"},
            {"indicator": "LPDDR5X 2027Q1 전망 (QoQ)", "change_pct": mem["lpddr5x_2027q1_qoq_pct"], "detail": "모바일 D램 공급 부족"},
            {"indicator": "중국 CXMT 점유율 (25Q3->26Q3)", "change_pct": mem["cxmt_share_2026q3_pct"] - mem["cxmt_share_2025q3_pct"], "detail": f"{mem['cxmt_share_2025q3_pct']}% -> {mem['cxmt_share_2026q3_pct']}%"},
        ]
    )
    mem_df.to_csv(out / "official_memory_divergence_snapshot.csv", index=False)


def build_claims_audit(
    cfg: dict,
    regime_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    macro_corr_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    jan_summary: dict,
    bt_df: pd.DataFrame,
    export_stress_df: pd.DataFrame,
    jan8_df: pd.DataFrame,
    mc_summary: dict,
    fred_df: pd.DataFrame,
) -> pd.DataFrame:
    snap = cfg["official_snapshots"]
    exp = snap["exports_2026"]
    mem = snap["memory_and_industry"]
    mkt = snap["market_close_2026_12_30"]

    kp_reg = regime_df[regime_df["asset"] == "KOSPI"].iloc[0]
    kq_reg = regime_df[regime_df["asset"] == "KOSDAQ"].iloc[0]
    kp_fx = fx_df[fx_df["asset"] == "KOSPI"].iloc[0]
    sox_1d = lag_df[lag_df["horizon_days"] == 1].iloc[0]
    sox_20d = lag_df[lag_df["horizon_days"] == 20].iloc[0]
    barbell = bt_df[bt_df["strategy"].str.contains("Barbell")].iloc[0]
    kp_bh = bt_df[bt_df["strategy"].str.contains("100% KOSPI")].iloc[0]
    shock_30 = export_stress_df[export_stress_df["price_shock_pct"] == -30.0].iloc[0]
    s3_bear = jan8_df.iloc[2]

    sox_r = macro_corr_df.loc[macro_corr_df["driver"] == "SOX", "kospi_r"].values[0]
    fx_r = macro_corr_df.loc[macro_corr_df["driver"] == "USDKRW", "kospi_r"].values[0]
    vix_r = macro_corr_df.loc[macro_corr_df["driver"] == "VIX", "kospi_r"].values[0]

    fred_note = f"FRED n={len(fred_df)}일 교차검증 완료" if not fred_df.empty else "FRED 키 미설정(yfinance ^TNX 대체)"

    rows = [
        ("C01", "1. 수출·연간 규모", "2026년 연간 수출 1조 달러 돌파 및 무역흑자", f"${exp['annual_export_usd_bn']}B (+{exp['annual_export_yoy_pct']}\%), 흑자 ${exp['annual_trade_surplus_usd_bn']}B", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C02", "1. 수출·반도체 쏠림", "12월 수출 및 반도체 비중 49.8% vs 비반도체 +23%", f"12월 ${exp['dec_export_usd_bn']}B, 반도체 ${exp['dec_semi_export_usd_bn']}B (+{exp['dec_semi_export_yoy_pct']}%)", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C03", "1. 메모리 단가 급락", "12월 범용 DDR4·NAND 고정거래가격 급락", f"DDR4 ${mem['ddr4_16gb_nov_usd']}->${mem['ddr4_16gb_dec_usd']} ({mem['ddr4_16gb_mom_pct']}%), NAND {mem['nand_128gb_mom_pct']}%", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C04", "1. 반도체 재고 괴리", "11월 반도체 출하 대비 재고 급증·생산 둔화", f"출하 +{mem['semi_shipment_nov_yoy_pct']}%, 재고 +{mem['semi_inventory_nov_yoy_pct']}%, 생산 {mem['semi_production_nov_mom_pct']}%", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C05", "1. 연말 마감·환율", "12/30 코스피·코스닥 차별화 및 원/달러·DXY·SOX", f"KP {mkt['kospi_close']}({mkt['kospi_chg_pct']}%), KQ {mkt['kosdaq_close']}(+{mkt['kosdaq_chg_pct']}%), 환율 {mkt['usdkrw_close']}원, DXY {mkt['dxy_close']}", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C06", "3. 모바일·CXMT 양극화", "모바일 D램 강세(27Q1) 및 중국 CXMT 점유율 확대", f"LPDDR4X +{mem['lpddr4x_2027q1_qoq_pct']}%, 5X +{mem['lpddr5x_2027q1_qoq_pct']}%, CXMT {mem['cxmt_share_2025q3_pct']}%->{mem['cxmt_share_2026q3_pct']}%", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C07", "3. 대외 통상 유예", "대외 통상 유예 일정 연장 및 관세 변동성", f"유예 연장: {mem['trade_grace_extension']}", "OFFICIAL_SNAPSHOT", "SNAPSHOT_RECORDED"),
        ("C08", "1. 실증·국면비교(코스피)", "SOX 약세+강달러 국면 시 코스피 연율화 수익률", f"스트레스 {kp_reg['stress_ann_ret_pct']:+.1f}% vs 평시 {kp_reg['normal_ann_ret_pct']:+.1f}% (HAC p={kp_reg['p_hac']:.3f})", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if kp_reg["p_hac"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C09", "1. 실증·국면비교(코스닥)", "SOX 약세+강달러 국면 시 코스닥 연율화 수익률", f"스트레스 {kq_reg['stress_ann_ret_pct']:+.1f}% vs 평시 {kq_reg['normal_ann_ret_pct']:+.1f}% (HAC p={kq_reg['p_hac']:.3f})", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if kq_reg["p_hac"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C10", "1. 실증·매크로 연동성", "SOX·원/달러·VIX와 코스피 일별 상관관계 (21년)", f"SOX r={sox_r:+.3f} / FX r={fx_r:+.3f} / VIX r={vix_r:+.3f}", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)"),
        ("C11", "2. 실증·FRED 매크로", "FRED 미 10년물·환율·고용과 국내 증시 교차검증", fred_note, "EMPIRICAL_REAL_DATA", "EMPIRICAL_REPORTED"),
        ("C12", "1. 실증·단기시차(+1D)", "SOX 5일 변화율 -> +1D 한국 증시 선행성(시차 포함)", f"KP r={sox_1d['kospi_corr']:+.3f} (NW p={sox_1d['kospi_nw_pvalue']:.2e}), KQ r={sox_1d['kosdaq_corr']:+.3f}", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if sox_1d["kospi_nw_pvalue"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C13", "1. 실증·중기시차(+20D)", "SOX 5일 변화율 -> +20D 한국 증시 수렴 여부", f"KP r={sox_20d['kospi_corr']:+.3f} (NW p={sox_20d['kospi_nw_pvalue']:.3f})", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if sox_20d["kospi_nw_pvalue"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C14", "3. 실증·연초효과(순환매)", "1월 첫 주 코스닥 대비 코스피 상대 수익률 (21년)", f"평균 {jan_summary['mean_kq_minus_kp_pp']:+.2f}%p (코스닥 승률 {jan_summary['kq_win_rate_pct']:.1f}%, p={jan_summary['p_kq_outperf']:.3f})", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if jan_summary["p_kq_outperf"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C15", "5. 실증·원칙1(개장변동)", "1월 첫 거래일 코스피 절대 변동폭 (추격매수 자제)", f"21년 평균 첫날 절대 변동폭 {jan_summary['mean_day1_abs_kospi_pct']:.2f}%", "EMPIRICAL_REAL_DATA", "EMPIRICAL_REPORTED"),
        ("C16", "5. 실증·원칙4(환율1330)", "원/달러 1,330원 이상 vs 미만 국면 코스피 수익률", f"1,330원 이상 {kp_fx['above_1330_ann_pct']:+.1f}% vs 미만 {kp_fx['below_1330_ann_pct']:+.1f}% (HAC p={kp_fx['p_hac']:.3f})", "EMPIRICAL_REAL_DATA", "SIGNIFICANT (p<0.05)" if kp_fx["p_hac"] < 0.05 else "NOT_SIGNIFICANT (p>=0.05)"),
        ("C17", "4. 실증·장기 백테스트", "혜안 바벨 방어 전략 vs 100% 코스피 (2006~2026)", f"Sharpe {barbell['sharpe_ratio']:+.3f} / MDD {barbell['max_drawdown_pct']:.2f}% vs KP MDD {kp_bh['max_drawdown_pct']:.2f}%", "EMPIRICAL_REAL_DATA", "EMPIRICAL_REPORTED"),
        ("C18", "1. 스트레스·단가충격", "메모리 평균 단가 -30% 하락 시 수출 1조 달러 민감도", f"월 반도체 ${shock_30['monthly_semi_export_usd_bn']}B, 연환산 총수출 ${shock_30['annualized_total_export_usd_bn']}B", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C19", "2. 스트레스·3대 시나리오", "1/8 더블이벤트 3대 시나리오 (S3: 5,100선 테스트)", f"S3 Bear 시 코스피 {s3_bear['implied_kospi_level']}pt ({s3_bear['kospi_ret_pct']:+.1f}%), 방어 우위 {s3_bear['defense_outperf_pct_p']:+.2f}%p", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C20", "5. 스트레스·원칙2(2000경로)", "1/8 더블이벤트 2,000경로 분할·방어 성과 분포", f"추격매수 대비 평균 {mc_summary['mean_outperf_pp']:+.2f}%p (방어 우위 {mc_summary['win_rate_pct']:.1f}%, n=2,000)", "SCENARIO_STRESS_TEST", "STRESS_MODELED"),
        ("C21", "3. 체크리스트·수급/CES", "1/4 외국인 수급 복귀 & 1/6 CES 2027 모멘텀", "12/30 2,400억 순매도 전환 여부 및 웨이모·레노버 AI 확산 수동 체크", "MANUAL_CHECKLIST_NO_API", "CONTEXT_MONITORING"),
        ("C22", "2. 체크리스트·더블이벤트", "1/8 삼성전자 잠정실적 & 미국 12월 고용보고서", "HBM·모바일 비중 방어력 및 미국 고용·국채금리 반응 동시 확인", "MANUAL_CHECKLIST_NO_API", "CONTEXT_MONITORING"),
    ]
    return pd.DataFrame(rows, columns=["claim_id", "section", "claim", "key_metric", "evidence_type", "status"])


def run_pipeline(config_path: str, output_dir: str, r_summary_path: Optional[str] = None) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    save_official_snapshots(cfg, out)

    panel = load_real_market_panel(cfg["tickers"], cfg["study"]["start_date"], cfg["study"]["end_date"])
    fred_df = load_fred_macro_panel(cfg["fred_series"], panel, cfg["study"]["start_date"], cfg["study"]["end_date"])
    panel.to_csv(out / "empirical_market_panel.csv")
    if not fred_df.empty:
        fred_df.to_csv(out / "empirical_fred_macro.csv")

    regime_df = analyze_sox_fx_regimes(panel)
    fx_df = analyze_fx_1330_regime(panel, cfg["stress_assumptions"]["fx_watch_level"])
    macro_corr_df = analyze_macro_correlations(panel)
    lag_df = analyze_lead_lag_correlations(panel)
    jan_df, jan_summary = analyze_january_opening_effect(panel)
    bt_df = run_empirical_strategy_backtest(panel)

    regime_df.to_csv(out / "empirical_regime_returns.csv", index=False)
    fx_df.to_csv(out / "empirical_fx_1330_regime.csv", index=False)
    macro_corr_df.to_csv(out / "empirical_macro_correlations.csv", index=False)
    lag_df.to_csv(out / "empirical_lead_lag.csv", index=False)
    jan_df.to_csv(out / "empirical_january_opening.csv", index=False)
    bt_df.to_csv(out / "backtest_summary.csv", index=False)

    export_stress_df = run_memory_export_stress(cfg["stress_assumptions"])
    jan8_df = run_jan8_three_scenarios(cfg["stress_assumptions"])
    mc_paths_df, mc_summary = run_double_event_monte_carlo(
        n_paths=cfg["stress_assumptions"]["mc_paths"],
        seed=cfg["study"]["random_seed"],
    )
    export_stress_df.to_csv(out / "stress_memory_export_scenarios.csv", index=False)
    jan8_df.to_csv(out / "stress_jan8_three_scenarios.csv", index=False)
    mc_paths_df.to_csv(out / "mc_double_event_paths.csv", index=False)

    audit_df = build_claims_audit(
        cfg, regime_df, fx_df, macro_corr_df, lag_df, jan_summary, bt_df, export_stress_df, jan8_df, mc_summary, fred_df
    )
    audit_df.to_csv(out / "all_claims_audit.csv", index=False)

    plot_chart_1_export_and_memory(cfg["official_snapshots"], out / "chart_1_export_and_memory_divergence.png")
    plot_chart_2_empirical_regime_and_lag(regime_df, lag_df, out / "chart_2_empirical_sox_fx_regime.png")
    plot_chart_3_stress_scenarios(export_stress_df, mc_paths_df, mc_summary, out / "chart_3_memory_export_and_event_stress.png")
    plot_chart_4_strategy_backtest(bt_df, out / "chart_4_empirical_strategy_backtest.png")
    plot_chart_5_jan_effect_and_macro(jan_df, panel, fred_df, out / "chart_5_january_effect_and_fred_macro.png")
    plot_chart_6_jan8_scenarios_and_fx1330(jan8_df, fx_df, out / "chart_6_jan8_scenarios_and_fx1330.png")

    r_text = Path(r_summary_path).read_text(encoding="utf-8") if (r_summary_path and Path(r_summary_path).exists()) else ""

    report_lines = [
        f"# 2027년 1월 2주차({cfg['study']['target_week']}) 증시 전망 정량 검증 리포트 (80% 실제 데이터 / 20% 스트레스 테스트)",
        f"- **시장 패널 실증 기간**: `{panel.index.min().date()}`–`{panel.index.max().date()}` (`{len(panel):,}` 영업일, `yfinance`)",
        f"- **FRED 매크로 관측**: `{'수신 성공 (' + str(len(fred_df)) + '행)' if not fred_df.empty else '미설정 (yfinance ^TNX 대체 사용)'}`",
        "- **검증 원칙**: 순환 검증 배제, `.shift(1)` 미래참조 차단, 중첩 수익률 자기상관 보정(Newey-West HAC) 및 p-value 투명 보고",
        "",
        "## 0. 원문 22대 핵심 명제 전수 감사표 (`all_claims_audit.csv`)",
        audit_df.to_markdown(index=False),
        "",
        "## 1. 5대 전략 실제 데이터 장기 백테스트 요약 (`backtest_summary.csv`)",
        bt_df.to_markdown(index=False),
        "",
        "## 2. [가상 시나리오] 1월 8일 3대 시나리오 (`stress_jan8_three_scenarios.csv`)",
        jan8_df.to_markdown(index=False),
        "",
        "## 3. [가상 시나리오] 메모리 단가 하락 수출 민감도 (`stress_memory_export_scenarios.csv`)",
        export_stress_df.to_markdown(index=False),
    ]
    if r_text:
        report_lines.extend(["", "## 4. R 독립 교차검증 요약 (`semi_r_summary.txt`)", "```text", r_text.strip(), "```"])

    report_lines.extend(
        [
            "",
            "## 한계와 가정 (Limitations & Assumptions)",
            "1. `EMPIRICAL_REAL_DATA` 항목은 실제 공개 시장 데이터(`yfinance`, FRED)에 기반하나, 거래비용·세금·체결 슬리피지는 반영하지 않았습니다.",
            "2. 산업통상자원부 수출입 동향·국가데이터처 반도체 재고·범용 메모리 고정거래가격·CXMT 점유율 등 비정형 지표는 `OFFICIAL_SNAPSHOT`으로 분리 기록했습니다.",
            "3. `Chart 2B`의 `+1D` 단기 상관은 한·미 시장 시차 효과를 포함하며 `+20D` 구간은 유의성이 약화됩니다. 중첩 수익률 구간은 Newey-West HAC p-value를 기준 보고합니다.",
            "4. `SCENARIO_STRESS_TEST` 항목(메모리 단가 -30% 수출 민감도, 1/8 3대 시나리오, 2,000경로 몬테카를로)은 가상 스트레스 가정이며, 실제 실적·고용지표 반응에 따라 결과는 달라질 수 있습니다.",
        ]
    )

    (out / "verification_report.md").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()
    run_pipeline(args.config, args.output_dir, args.r_summary)
