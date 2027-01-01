from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def _hac_ols_pvalue(y: pd.Series, x: pd.Series, maxlags: int = 5) -> float:
    df = pd.DataFrame({"y": y, "x": x.astype(float)}).dropna()
    if len(df) < 30 or df["x"].nunique() < 2:
        return float("nan")
    X = sm.add_constant(df["x"])
    model = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return float(model.pvalues.iloc[1])


def analyze_sox_fx_regimes(panel: pd.DataFrame) -> pd.DataFrame:
    """Compare KOSPI, KOSDAQ, Samsung returns under SOX-Weak + Strong-USD regime."""
    df = panel.copy()
    df["stress_regime"] = (df["sox_ret_5d"].shift(1) < 0) & (
        df["usdkrw"].shift(1) > df["usdkrw_ma60"].shift(1)
    )
    df = df.dropna(subset=["stress_regime", "kospi_ret", "kosdaq_ret"])

    rows = []
    for asset, col in [("KOSPI", "kospi_ret"), ("KOSDAQ", "kosdaq_ret"), ("Samsung", "samsung_ret")]:
        if col not in df.columns:
            continue
        normal = df.loc[~df["stress_regime"], col].dropna()
        stress = df.loc[df["stress_regime"], col].dropna()
        _, p_welch = stats.ttest_ind(stress, normal, equal_var=False)
        p_hac = _hac_ols_pvalue(df[col], df["stress_regime"], maxlags=5)
        rows.append(
            {
                "asset": asset,
                "normal_ann_ret_pct": round(float(normal.mean() * 252 * 100), 2),
                "stress_ann_ret_pct": round(float(stress.mean() * 252 * 100), 2),
                "spread_ann_pp": round(float((stress.mean() - normal.mean()) * 252 * 100), 2),
                "n_normal": int(len(normal)),
                "n_stress": int(len(stress)),
                "p_welch": round(float(p_welch), 6),
                "p_hac": round(float(p_hac), 6),
            }
        )
    return pd.DataFrame(rows)


def analyze_fx_1330_regime(panel: pd.DataFrame, fx_threshold: float = 1330.0) -> pd.DataFrame:
    """Verify Principle 4: KR equity returns when USD/KRW >= 1,330 vs < 1,330 (shift(1))."""
    df = panel.copy()
    df["high_fx"] = df["usdkrw"].shift(1) >= fx_threshold
    df = df.dropna(subset=["high_fx", "kospi_ret", "kosdaq_ret"])

    rows = []
    for asset, col in [("KOSPI", "kospi_ret"), ("KOSDAQ", "kosdaq_ret"), ("Samsung", "samsung_ret")]:
        if col not in df.columns:
            continue
        low = df.loc[~df["high_fx"], col].dropna()
        high = df.loc[df["high_fx"], col].dropna()
        p_hac = _hac_ols_pvalue(df[col], df["high_fx"], maxlags=5)
        rows.append(
            {
                "asset": asset,
                "below_1330_ann_pct": round(float(low.mean() * 252 * 100), 2),
                "above_1330_ann_pct": round(float(high.mean() * 252 * 100), 2),
                "n_below": int(len(low)),
                "n_above": int(len(high)),
                "p_hac": round(float(p_hac), 6),
            }
        )
    return pd.DataFrame(rows)


def analyze_macro_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    """Contemporaneous Pearson correlations between KR equities and SOX/USDKRW/DXY/US10Y/VIX."""
    drivers = [
        ("SOX", "sox_ret"),
        ("USDKRW", "usdkrw_ret"),
        ("DXY", "dxy_ret"),
        ("US10Y_bp", "us10y_chg_bp"),
        ("VIX", "vix_ret"),
    ]
    rows = []
    for name, col in drivers:
        if col not in panel.columns:
            continue
        v_kp = panel[["kospi_ret", col]].dropna()
        v_kq = panel[["kosdaq_ret", col]].dropna()
        r_kp, p_kp = stats.pearsonr(v_kp["kospi_ret"], v_kp[col])
        r_kq, p_kq = stats.pearsonr(v_kq["kosdaq_ret"], v_kq[col])
        rows.append(
            {
                "driver": name,
                "kospi_r": round(float(r_kp), 4),
                "kospi_p": float(p_kp),
                "kosdaq_r": round(float(r_kq), 4),
                "kosdaq_p": float(p_kq),
                "n_obs": int(len(v_kp)),
            }
        )
    return pd.DataFrame(rows)


def analyze_lead_lag_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    """Lead-lag Pearson correlation & Newey-West HAC p-values of 5D SOX changes vs forward KR returns."""
    horizons = [1, 5, 10, 20]
    rows = []
    for h in horizons:
        fwd_kp = panel["kospi"].pct_change(h).shift(-h)
        fwd_kq = panel["kosdaq"].pct_change(h).shift(-h)

        valid_kp = pd.DataFrame({"x": panel["sox_ret_5d"], "y": fwd_kp}).dropna()
        valid_kq = pd.DataFrame({"x": panel["sox_ret_5d"], "y": fwd_kq}).dropna()

        r_kp, p_kp = stats.pearsonr(valid_kp["x"], valid_kp["y"])
        r_kq, p_kq = stats.pearsonr(valid_kq["x"], valid_kq["y"])
        nw_kp = _hac_ols_pvalue(valid_kp["y"], valid_kp["x"], maxlags=max(5, h))
        nw_kq = _hac_ols_pvalue(valid_kq["y"], valid_kq["x"], maxlags=max(5, h))

        rows.append(
            {
                "horizon_days": h,
                "kospi_corr": round(float(r_kp), 4),
                "kospi_pvalue": round(float(p_kp), 6),
                "kospi_nw_pvalue": round(float(nw_kp), 6),
                "kosdaq_corr": round(float(r_kq), 4),
                "kosdaq_pvalue": round(float(p_kq), 6),
                "kosdaq_nw_pvalue": round(float(nw_kq), 6),
            }
        )
    return pd.DataFrame(rows)


def analyze_january_opening_effect(panel: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Empirical 21-year check of January 1st trading week: volatility & KOSDAQ vs KOSPI."""
    df = panel.copy()
    df["year"] = df.index.year
    df["month"] = df.index.month

    records = []
    for yr, grp in df.groupby("year"):
        jan_grp = grp[grp["month"] == 1]
        if len(jan_grp) < 5:
            continue
        first_5d = jan_grp.iloc[:5]
        kp_5d = float((1 + first_5d["kospi_ret"]).prod() - 1) * 100
        kq_5d = float((1 + first_5d["kosdaq_ret"]).prod() - 1) * 100
        day1_abs_kp = float(abs(first_5d["kospi_ret"].iloc[0])) * 100
        day1_abs_kq = float(abs(first_5d["kosdaq_ret"].iloc[0])) * 100
        records.append(
            {
                "year": int(yr),
                "jan_w1_kospi_pct": round(kp_5d, 2),
                "jan_w1_kosdaq_pct": round(kq_5d, 2),
                "kq_minus_kp_pp": round(kq_5d - kp_5d, 2),
                "day1_abs_kospi_pct": round(day1_abs_kp, 2),
                "day1_abs_kosdaq_pct": round(day1_abs_kq, 2),
            }
        )

    res_df = pd.DataFrame(records)
    _, p_kq_outperf = stats.ttest_1samp(res_df["kq_minus_kp_pp"], 0.0)
    summary = {
        "n_years": int(len(res_df)),
        "mean_jan_w1_kospi_pct": round(float(res_df["jan_w1_kospi_pct"].mean()), 2),
        "mean_jan_w1_kosdaq_pct": round(float(res_df["jan_w1_kosdaq_pct"].mean()), 2),
        "mean_kq_minus_kp_pp": round(float(res_df["kq_minus_kp_pp"].mean()), 2),
        "kq_win_rate_pct": round(float((res_df["kq_minus_kp_pp"] > 0).mean() * 100), 1),
        "p_kq_outperf": round(float(p_kq_outperf), 4),
        "mean_day1_abs_kospi_pct": round(float(res_df["day1_abs_kospi_pct"].mean()), 2),
    }
    return res_df, summary


def _compute_perf_metrics(ret: pd.Series, name: str) -> Dict[str, float | str]:
    ret = ret.dropna()
    cum = (1 + ret).cumprod()
    n_years = len(ret) / 252.0
    cagr = float((cum.iloc[-1] ** (1.0 / n_years) - 1.0) * 100) if n_years > 0 else 0.0
    vol = float(ret.std() * np.sqrt(252) * 100)
    sharpe = float((ret.mean() * 252) / (ret.std() * np.sqrt(252))) if ret.std() > 0 else 0.0
    dd = cum / cum.cummax() - 1.0
    mdd = float(dd.min() * 100)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    return {
        "strategy": name,
        "cagr_pct": round(cagr, 2),
        "annual_vol_pct": round(vol, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(mdd, 2),
        "calmar_ratio": round(calmar, 3),
    }


def run_empirical_strategy_backtest(panel: pd.DataFrame) -> pd.DataFrame:
    """5-strategy long-term backtest strictly using shift(1) signals (no look-ahead bias)."""
    df = panel.dropna(subset=["kospi_ret", "kosdaq_ret", "samsung_ret", "usdkrw_ret"]).copy()

    fx_stress = (df["usdkrw"].shift(1) > df["usdkrw_ma60"].shift(1)).fillna(False)
    sox_weak = (df["sox_ret_5d"].shift(1) < 0).fillna(False)
    double_stress = fx_stress & sox_weak
    cash_daily = 0.025 / 252.0

    s1 = df["kospi_ret"]
    s2 = df["kosdaq_ret"]
    s3 = df["samsung_ret"]
    s4 = np.where(fx_stress, 0.5 * df["kospi_ret"] + 0.5 * cash_daily, df["kospi_ret"])
    s5 = np.where(
        double_stress,
        0.30 * df["kospi_ret"]
        + 0.20 * df["kosdaq_ret"]
        + 0.20 * df["usdkrw_ret"]
        + 0.30 * cash_daily,
        0.50 * df["kospi_ret"] + 0.30 * df["kosdaq_ret"] + 0.20 * cash_daily,
    )

    metrics = [
        _compute_perf_metrics(pd.Series(s1, index=df.index), "1. 100% KOSPI Buy & Hold"),
        _compute_perf_metrics(pd.Series(s2, index=df.index), "2. 100% KOSDAQ Buy & Hold"),
        _compute_perf_metrics(pd.Series(s3, index=df.index), "3. 100% Samsung (Semi Proxy)"),
        _compute_perf_metrics(pd.Series(s4, index=df.index), "4. FX-Regime Cash Buffer (KOSPI)"),
        _compute_perf_metrics(pd.Series(s5, index=df.index), "5. Hyean Barbell Defense (KP+KQ+FX+Cash)"),
    ]
    return pd.DataFrame(metrics)
