from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import requests
import yfinance as yf


def _extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float, name=ticker)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            s = df["Close"]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            return s.astype(float).rename(ticker)
    if "Close" in df.columns:
        return df["Close"].astype(float).rename(ticker)
    return df.iloc[:, 0].astype(float).rename(ticker)


def load_real_market_panel(
    tickers: Dict[str, str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Load 80% real historical market data from Yahoo Finance."""
    series_map = {}
    for col_name, symbol in tickers.items():
        raw = yf.download(
            symbol,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True,
        )
        s = _extract_close_series(raw, col_name)
        if not s.empty:
            s.index = pd.to_datetime(s.index).tz_localize(None)
            series_map[col_name] = s

    panel = pd.DataFrame(series_map).sort_index()
    panel = panel.ffill().dropna(subset=["kospi", "kosdaq", "sox", "usdkrw"])

    for col in ["kospi", "kosdaq", "sox", "nasdaq", "samsung", "skhynix", "usdkrw", "dxy", "vix"]:
        if col in panel.columns:
            panel[f"{col}_ret"] = panel[col].pct_change()

    if "us10y" in panel.columns:
        panel["us10y_chg_bp"] = panel["us10y"].diff() * 100.0

    panel["kq_minus_kp_ret"] = panel["kosdaq_ret"] - panel["kospi_ret"]
    panel["usdkrw_ma60"] = panel["usdkrw"].rolling(60).mean()
    panel["sox_ret_5d"] = panel["sox"].pct_change(5)
    panel["usdkrw_ret_5d"] = panel["usdkrw"].pct_change(5)
    panel["dxy_ret_5d"] = panel["dxy"].pct_change(5) if "dxy" in panel.columns else np.nan
    panel["kospi_ma5w"] = panel["kospi"].rolling(25).mean()
    panel["kospi_ma20w"] = panel["kospi"].rolling(100).mean()

    return panel.dropna(subset=["kospi_ret", "kosdaq_ret", "sox_ret", "usdkrw_ret"])


def load_fred_macro_panel(
    fred_series: Dict[str, str],
    market_panel: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Load real macro series from FRED API and align with KR market returns."""
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        return pd.DataFrame()

    frames = {}
    url = "https://api.stlouisfed.org/fred/series/observations"
    for col_name, series_id in fred_series.items():
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
        }
        try:
            resp = requests.get(url, params=params, timeout=20)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            df = pd.DataFrame(obs)
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                frames[col_name] = df.set_index("date")["value"].dropna()
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    fred_df = pd.DataFrame(frames).sort_index().ffill()
    if "dgs10" in fred_df.columns:
        fred_df["dgs10_chg_bp"] = fred_df["dgs10"].diff() * 100.0
    if "dexkous" in fred_df.columns:
        fred_df["dexkous_ret"] = fred_df["dexkous"].pct_change()
    if "payems" in fred_df.columns:
        fred_df["payems_mom_k"] = fred_df["payems"].diff()

    aligned = market_panel[["kospi_ret", "kosdaq_ret", "samsung_ret"]].join(fred_df, how="inner")
    return aligned.dropna(subset=["kospi_ret"])
