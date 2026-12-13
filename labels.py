"""HarvestStat yield labels and per-series trends."""
import numpy as np
import pandas as pd

from .config import Config

SERIES_KEYS = ["fnid", "product", "season_name", "crop_production_system"]


def load_harveststat(cfg: Config, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (series, harvest_year) with log_yield and the season window."""
    d = pd.read_csv(cfg.harveststat_csv) if df is None else df.copy()
    d = d[d["product"].isin(cfg.products)]
    d = d[d["qc_flag"].isin(cfg.keep_qc_flags)]
    d = d[d["harvest_year"] >= cfg.min_harvest_year]
    lo, hi = cfg.yield_range
    d = d[np.isfinite(d["yield"]) & d["yield"].between(lo, hi)]
    if cfg.drop_irrigated:
        d = d[~d["crop_production_system"].astype(str).str.contains("irrigat", case=False)]

    d = d.drop_duplicates(SERIES_KEYS + ["harvest_year"])
    d["series_id"] = d[SERIES_KEYS].astype(str).agg("|".join, axis=1)
    n = d.groupby("series_id")["harvest_year"].transform("nunique")
    d = d[n >= cfg.min_years_per_series].copy()

    d["log_yield"] = np.log(d["yield"])
    dev = (d["log_yield"] - d.groupby("series_id")["log_yield"].transform("median")).abs()
    d = d[dev <= cfg.max_log_dev_from_median]
    n = d.groupby("series_id")["harvest_year"].transform("nunique")
    d = d[n >= cfg.min_years_per_series].copy()
    d = add_season_window(d, cfg)
    return d.sort_values(["series_id", "harvest_year"]).reset_index(drop=True)


def add_season_window(d: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Season length (planting to harvest, capped) and the window's first month."""
    d = d.copy()
    length = (d["harvest_month"] - d["planting_month"]) % 12
    length = length.where(length > 0, 12)
    n = np.minimum(length, cfg.max_season_months)
    # absolute month index (year*12 + month-1) of the harvest month
    harvest_idx = d["harvest_year"] * 12 + (d["harvest_month"] - 1)
    start_idx = harvest_idx - n
    d["n_months"] = n.astype(int)
    d["start_idx"] = start_idx.astype(int)          # month index of k = 0
    d["start_year"] = (start_idx // 12).astype(int)
    d["start_month"] = (start_idx % 12 + 1).astype(int)
    return d



def fit_trends(train: pd.DataFrame, min_years: int) -> pd.DataFrame:
    """OLS trend of log yield on year per series. Short series get a flat mean."""
    g = train.groupby("series_id")
    x = train["harvest_year"] - 2000.0
    y = train["log_yield"]
    sx, sy = g["harvest_year"].transform("mean") - 2000.0, g["log_yield"].transform("mean")
    tmp = pd.DataFrame({"series_id": train["series_id"], "dxdy": (x - sx) * (y - sy),
                        "dx2": (x - sx) ** 2})
    agg = tmp.groupby("series_id")[["dxdy", "dx2"]].sum()
    n = g.size()
    means = pd.DataFrame({"mx": g["harvest_year"].mean() - 2000.0, "my": g["log_yield"].mean()})
    b = (agg["dxdy"] / agg["dx2"].replace(0, np.nan)).fillna(0.0)
    b[n < min_years] = 0.0
    # cap slopes at +/-6%/yr
    b = b.clip(-0.06, 0.06)
    a = means["my"] - b * means["mx"]
    out = pd.DataFrame({"a": a, "b": b, "n_train": n,
                        "first_year": g["harvest_year"].min(), "last_year": g["harvest_year"].max()})
    resid = pd.Series(train["log_yield"].to_numpy() - trend_predict(train, out), index=train.index)
    out["resid_sd"] = resid.groupby(train["series_id"]).std().reindex(out.index).fillna(resid.std())
    return out


MAX_EXTRAPOLATION_YEARS = 3


def trend_predict(rows: pd.DataFrame, trends: pd.DataFrame) -> np.ndarray:
    """Trend at each row's year; held flat 3+ years past the last observation."""
    t = trends.reindex(rows["series_id"])
    yr = np.clip(rows["harvest_year"].to_numpy(dtype=float),
                 t["first_year"].to_numpy(dtype=float),
                 t["last_year"].to_numpy(dtype=float) + MAX_EXTRAPOLATION_YEARS)
    return t["a"].to_numpy() + t["b"].to_numpy() * (yr - 2000.0)


def observed_anomalies(labels: pd.DataFrame, min_years: int = 5) -> pd.DataFrame:
    """Anomalies vs the full-period trend. For display only, not training."""
    tr = fit_trends(labels, min_years)
    out = labels.copy()
    out["trend_log"] = trend_predict(out, tr)
    out["anom_log"] = out["log_yield"] - out["trend_log"]
    out["anom_pct"] = np.expm1(out["anom_log"])
    return out
