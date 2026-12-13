"""Season-aligned feature matrices from monthly unit data."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, VARIABLE_LATENCY, LOW_IS_BAD, HIGH_IS_BAD


def load_monthly(features_dir: Path, variables) -> pd.DataFrame:
    """Read Earth Engine CSV exports; fill cropland-weighted gaps with area means."""
    files = sorted(Path(features_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSVs in {features_dir}. Run the extraction notebook first.")
    m = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    for v in variables:
        if v not in m:
            m[v] = np.nan
        if f"{v}_all" in m:
            m[v] = m[v].fillna(m[f"{v}_all"])
    m = m[["fnid", "year", "month", *variables]]
    m = m.drop_duplicates(["fnid", "year", "month"], keep="last")
    m["month_idx"] = m["year"] * 12 + m["month"] - 1
    return m.reset_index(drop=True)


class SeasonFeatures:
    """Monthly data laid out per season, k = -pre_season_months .. harvest.

    Values are z-scores against each unit's calendar-month mean over
    cfg.climatology_years.
    """

    def __init__(self, labels: pd.DataFrame, monthly: pd.DataFrame, cfg: Config):
        self.cfg = cfg
        self.vars = [v for v in cfg.variables if v in monthly]
        self.ks = np.arange(-cfg.pre_season_months, cfg.max_season_months + 1)
        self.labels = labels.reset_index(drop=True)
        self.n = self.labels["n_months"].to_numpy()

        lo, hi = cfg.climatology_years
        base = monthly[(monthly["year"] >= lo) & (monthly["year"] <= hi)]
        clim = base.groupby(["fnid", "month"])[self.vars].agg(["mean", "std"])
        clim.columns = [f"{a}__{b}" for a, b in clim.columns]

        N, K = len(self.labels), len(self.ks)
        rec = np.repeat(np.arange(N), K)
        kk = np.tile(self.ks, N)
        long = pd.DataFrame({
            "rec": rec, "k": kk,
            "fnid": np.repeat(self.labels["fnid"].to_numpy(), K),
            "month_idx": np.repeat(self.labels["start_idx"].to_numpy(), K) + kk,
        })
        long["month"] = long["month_idx"] % 12 + 1
        long = long.merge(monthly[["fnid", "month_idx", *self.vars]], on=["fnid", "month_idx"], how="left")
        long = long.merge(clim, left_on=["fnid", "month"], right_index=True, how="left")
        long = long.sort_values(["rec", "k"])

        self.raw, self.z, self.clim_mean = {}, {}, {}
        for v in self.vars:
            x = long[v].to_numpy().reshape(N, K)
            mu = long[f"{v}__mean"].to_numpy().reshape(N, K)
            sd = long[f"{v}__std"].to_numpy().reshape(N, K)
            sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, np.nan)
            self.raw[v], self.clim_mean[v] = x, mu
            self.z[v] = np.clip((x - mu) / sd, -5, 5)

    def last_k(self, lead) -> np.ndarray:
        """Last complete month k at a given lead."""
        if lead == "end":
            return self.n.copy()
        return np.minimum(int(lead) - 1, self.n)

    def matrix(self, lead) -> pd.DataFrame:
        last = self.last_k(lead)
        cols = {}
        in_season_k = self.ks[None, :] >= 0
        for v in self.vars:
            lat = VARIABLE_LATENCY.get(v, 0)
            allowed = (self.ks[None, :] <= (last - lat)[:, None]) & (self.ks[None, :] <= self.n[:, None])
            z = np.where(allowed, self.z[v], np.nan)
            for j, k in enumerate(self.ks):
                cols[f"{v}_z_m{k}"] = z[:, j]
            zs = np.where(in_season_k, z, np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cols[f"{v}_z_mean"] = np.nanmean(zs, axis=1)
                if v in LOW_IS_BAD:
                    cols[f"{v}_z_min"] = np.nanmin(zs, axis=1)
                if v in HIGH_IS_BAD:
                    cols[f"{v}_z_max"] = np.nanmax(zs, axis=1)
                if v in ("ndvi", "evi"):
                    cols[f"{v}_z_peak"] = np.nanmax(zs, axis=1)
                if v == "precip":
                    num = np.nansum(np.where(allowed & in_season_k, self.raw[v], np.nan), axis=1)
                    den = np.nansum(np.where(allowed & in_season_k, self.clim_mean[v], np.nan), axis=1)
                    cols["precip_ratio"] = np.where(den > 0, num / den, np.nan)
        X = pd.DataFrame(cols, index=self.labels.index)
        X["frac_season_seen"] = (np.maximum(last, -1) + 1) / (self.n + 1)
        X["n_months"] = self.n
        X["start_month"] = self.labels["start_month"].to_numpy()
        return X
