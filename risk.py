"""Aggregation, risk classes and dashboard output."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def classify(pct: np.ndarray, cfg: Config) -> np.ndarray:
    return pd.cut(pct, bins=list(cfg.risk_bins), labels=list(cfg.risk_labels)).astype(str)


def add_pct(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for a, b in (("pred_anom", "pred_pct"), ("p10_anom", "p10_pct"), ("p90_anom", "p90_pct"), ("obs_anom", "obs_pct")):
        if a in df:
            df[b] = np.expm1(df[a])
    # weight = trend production
    df["w"] = np.exp(df["trend_log"]) * df["area"].fillna(df["area"].median())
    return df


def aggregate(df: pd.DataFrame, keys: list[str], cfg: Config) -> pd.DataFrame:
    """Production-weighted % change vs trend."""
    df = add_pct(df)
    cols = [c for c in ("pred_pct", "p10_pct", "p90_pct", "obs_pct") if c in df]

    def f(g):
        w = g["w"].to_numpy()
        r = {c: float(np.nansum(w * g[c]) / np.nansum(w * g[c].notna())) for c in cols}
        if "prob_shortfall" in g:
            r["prob_shortfall"] = float(np.nansum(w * g["prob_shortfall"]) / w.sum())
        r["crops"] = ", ".join(sorted(g["product"].unique()))
        return pd.Series(r)

    out = df.groupby(keys).apply(f, include_groups=False).reset_index()
    if "pred_pct" in out:
        out["risk_class"] = classify(out["pred_pct"].to_numpy(), cfg)
    return out


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def build_dashboard_data(boundaries, observed: pd.DataFrame, cfg: Config, backtest=None,
                         forecast=None, metrics=None, source="model", simplify_deg=0.02,
                         path: Path | None = None) -> dict:
    """JSON consumed by the dashboard. Backtest shows the end-of-season lead."""
    obs = observed.rename(columns={"anom_log": "obs_anom"})
    obs_u = aggregate(obs, ["fnid", "harvest_year"], cfg)
    obs_c = aggregate(obs, ["country", "harvest_year"], cfg)

    used = set(obs_u["fnid"])
    g = boundaries[boundaries["fnid"].isin(used)][["fnid", "country", "admin_1", "admin_2", "geometry"]].copy()
    g["geometry"] = g.geometry.simplify(simplify_deg, preserve_topology=True)
    gj = json.loads(g.to_json(drop_id=True))
    for ft in gj["features"]:
        ft["geometry"] = _round_geom(ft["geometry"])

    data = {
        "meta": {"source": source, "shortfall_threshold": cfg.shortfall_threshold,
                 "risk_bins": list(cfg.risk_bins)[1:-1], "risk_labels": list(cfg.risk_labels)},
        "geojson": gj,
        "years": sorted(int(y) for y in obs_u["harvest_year"].unique()),
        "observed": {}, "observed_country": {}, "backtest": {}, "forecast": {}, "metrics": metrics or {},
    }
    for r in obs_u.itertuples():
        data["observed"].setdefault(r.fnid, {})[str(r.harvest_year)] = _r(r.obs_pct)
    for r in obs_c.itertuples():
        data["observed_country"].setdefault(r.country, {})[str(r.harvest_year)] = _r(r.obs_pct)

    if backtest is not None and len(backtest):
        bt = backtest[backtest["lead"] == "end"]
        bu = aggregate(bt, ["fnid", "harvest_year"], cfg)
        for r in bu.itertuples():
            data["backtest"].setdefault(r.fnid, {})[str(r.harvest_year)] = {
                "pct": _r(r.pred_pct), "p10": _r(r.p10_pct), "p90": _r(r.p90_pct),
                "prob": _r(r.prob_shortfall), "obs": _r(r.obs_pct)}
    if forecast is not None and len(forecast):
        fu = aggregate(forecast, ["fnid"], cfg)
        data["forecast_as_of"] = str(forecast["as_of"].iloc[0])
        for r in fu.itertuples():
            data["forecast"][r.fnid] = {"pct": _r(r.pred_pct), "p10": _r(r.p10_pct), "p90": _r(r.p90_pct),
                                        "prob": _r(r.prob_shortfall), "class": r.risk_class, "crops": r.crops}
        fcc = aggregate(forecast, ["country"], cfg)
        data["forecast_country"] = {r.country: {"pct": _r(r.pred_pct), "prob": _r(r.prob_shortfall),
                                                "class": r.risk_class} for r in fcc.itertuples()}
    if path:
        Path(path).write_text(json.dumps(data, separators=(",", ":")))
    return data


def _round_geom(geom, nd=3):
    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], nd), round(c[1], nd)]
    geom["coordinates"] = rnd(geom["coordinates"])
    return geom


def write_standalone_dashboard(data: dict | str | Path, out_path, template: Path | None = None) -> Path:
    """Single HTML file with the data embedded. Leaflet loads from a CDN."""
    template = Path(template or Path(__file__).with_name("dashboard_template.html"))
    html = template.read_text()
    if not isinstance(data, dict):
        data = json.loads(Path(data).read_text())
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    old = "fetch('dashboard_data.json').then(r => r.json()).then(d => load(d, true))"
    if old not in html:
        raise ValueError("Dashboard template not recognised")
    html = html.replace(old, "Promise.resolve(EMBEDDED).then(d => load(d, true))")
    html = html.replace("<script src=\"https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js\"></script>",
                        "<script>const EMBEDDED = " + blob + ";</script>\n"
                        "<script src=\"https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js\"></script>")
    out_path = Path(out_path)
    out_path.write_text(html)
    return out_path
