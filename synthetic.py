"""Fake monthly predictors for tests.

With signal > 0 the predictors carry yield information the model should pick up;
with signal = 0 they are noise, and backtest skill should stay near zero.
"""
import numpy as np
import pandas as pd

from .config import Config
from .labels import observed_anomalies


def synthetic_monthly(labels: pd.DataFrame, cfg: Config, signal: float = 0.8, seed: int = 0,
                      years=range(2000, 2027)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fnids = labels["fnid"].unique()
    yrs = np.array(list(years))
    idx = pd.MultiIndex.from_product([fnids, yrs, np.arange(1, 13)], names=["fnid", "year", "month"])
    m = idx.to_frame(index=False)
    m["month_idx"] = m["year"] * 12 + m["month"] - 1

    contrib = {v: np.zeros(len(m)) for v in ("ndvi", "precip", "swvl1", "lst_day")}
    if signal > 0:
        an = observed_anomalies(labels)
        z = (an["anom_log"] / an.groupby("series_id")["anom_log"].transform("std")).clip(-4, 4).fillna(0)
        pos = pd.Series(np.arange(len(m)), index=pd.MultiIndex.from_frame(m[["fnid", "month_idx"]]))
        acc = {v: np.zeros(len(m)) for v in contrib}
        cnt = np.zeros(len(m))
        for k in range(0, cfg.max_season_months + 1):
            ok = an["n_months"] >= k
            keys = pd.MultiIndex.from_arrays([an.loc[ok, "fnid"], an.loc[ok, "start_idx"] + k])
            p = pos.reindex(keys).to_numpy()
            good = ~np.isnan(p)
            p = p[good].astype(int)
            zz = z[ok].to_numpy()[good]
            frac = k / np.maximum(an.loc[ok, "n_months"].to_numpy()[good], 1)
            w_veg = np.exp(-((frac - 0.65) ** 2) / 0.08)
            w_rain = np.exp(-((frac - 0.3) ** 2) / 0.08)
            np.add.at(acc["ndvi"], p, zz * w_veg)
            np.add.at(acc["precip"], p, zz * w_rain)
            np.add.at(acc["swvl1"], p, zz * w_rain)
            np.add.at(acc["lst_day"], p, -zz * w_veg)
            np.add.at(cnt, p, 1)
        for v in contrib:
            contrib[v] = signal * np.where(cnt > 0, acc[v] / np.maximum(cnt, 1), 0)

    season = np.sin(2 * np.pi * (m["month"] - 3) / 12)
    base = {"ndvi": (0.35, 0.15, 0.06), "evi": (0.25, 0.1, 0.05), "lst_day": (32, 4, 2.0),
            "precip": (80, 60, 30), "rain_days": (8, 6, 3), "t2m": (25, 3, 1.0), "t2m_max": (31, 3, 1.2),
            "swvl1": (0.22, 0.08, 0.04), "pet": (150, 30, 12), "aet": (70, 40, 15)}
    for v, (mu, amp, sd) in base.items():
        noise = rng.normal(0, 1, len(m)) + contrib.get(v, 0)
        m[v] = mu + amp * season + sd * noise
    m["precip"] = m["precip"].clip(lower=0)
    return m
