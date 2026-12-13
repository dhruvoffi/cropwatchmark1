"""Models, backtest and forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss

from .config import Config
from .labels import fit_trends, trend_predict
from .features import SeasonFeatures

CATS = ["country_code", "product", "season_name"]


def _categories(labels):
    return {c: sorted(labels[c].astype(str).unique()) for c in CATS}


def _lag_anomaly(rows: pd.DataFrame, history: pd.DataFrame, trends: pd.DataFrame) -> np.ndarray:
    """Last season's anomaly for the same series."""
    h = history[["series_id", "harvest_year", "log_yield"]].copy()
    h["anom"] = h["log_yield"] - trend_predict(h, trends)
    h["harvest_year"] += 1                      # value becomes the 'lag' of next year
    m = rows[["series_id", "harvest_year"]].merge(h[["series_id", "harvest_year", "anom"]],
                                                    on=["series_id", "harvest_year"], how="left")
    return m["anom"].to_numpy()


def design(rows, Xsat, trends, history, cats, cfg: Config) -> pd.DataFrame:
    X = Xsat.loc[rows.index].copy()
    for c in CATS:
        X[c] = pd.Categorical(rows[c].astype(str), categories=cats[c])
    t = trends.reindex(rows["series_id"])
    X["series_resid_sd"] = t["resid_sd"].to_numpy()
    X["series_n_years"] = t["n_train"].to_numpy()
    X["trend_slope"] = t["b"].to_numpy()
    if cfg.use_lag_anomaly:
        X["lag1_anom"] = _lag_anomaly(rows, history, trends)
    return X


def _fit_set(X, y, cfg: Config):
    p = dict(cfg.lgbm_params, random_state=cfg.random_state)
    reg = lgb.LGBMRegressor(objective="huber", alpha=0.3, **p).fit(X, y)
    q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **p).fit(X, y)
    q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **p).fit(X, y)
    ev = (y < np.log1p(cfg.shortfall_threshold)).astype(int)
    clf = lgb.LGBMClassifier(objective="binary", **p).fit(X, ev) if 0 < ev.mean() < 1 else None
    return dict(reg=reg, q10=q10, q90=q90, clf=clf, base_rate=float(ev.mean()))


def _predict_set(m, X):
    pred = m["reg"].predict(X)
    lo, hi = m["q10"].predict(X), m["q90"].predict(X)
    lo, hi = np.minimum(lo, pred), np.maximum(hi, pred)
    s = m.get("interval_scale", 1.0)
    lo, hi = pred - s * (pred - lo), pred + s * (hi - pred)
    prob = m["clf"].predict_proba(X)[:, 1] if m["clf"] is not None else np.full(len(X), m["base_rate"])
    return pred, lo, hi, prob


def backtest(labels: pd.DataFrame, sf: SeasonFeatures, cfg: Config, leads=None, verbose=True) -> pd.DataFrame:
    """For each test year Y, train on years < Y and predict Y."""
    leads = leads or cfg.leads
    cats = _categories(labels)
    Xs = {lead: sf.matrix(lead) for lead in leads}
    out = []
    for Y in cfg.test_years:
        tr = labels[labels["harvest_year"] < Y]
        te = labels[labels["harvest_year"] == Y]
        if len(te) == 0 or len(tr) < 500:
            continue
        trends = fit_trends(tr, cfg.min_train_years_for_trend)
        te = te[te["series_id"].map(trends["n_train"]).fillna(0) >= cfg.min_train_years_for_trend]
        if len(te) == 0:
            continue
        y_tr = np.clip(tr["log_yield"].to_numpy() - trend_predict(tr, trends), -cfg.target_clip, cfg.target_clip)
        trend_te = trend_predict(te, trends)
        for lead in leads:
            Xtr = design(tr, Xs[lead], trends, tr, cats, cfg)
            Xte = design(te, Xs[lead], trends, tr, cats, cfg)
            m = _fit_set(Xtr, y_tr, cfg)
            pred, lo, hi, prob = _predict_set(m, Xte)
            out.append(pd.DataFrame({
                "series_id": te["series_id"].to_numpy(), "fnid": te["fnid"].to_numpy(),
                "country": te["country"].to_numpy(), "country_code": te["country_code"].to_numpy(),
                "product": te["product"].to_numpy(), "season_name": te["season_name"].to_numpy(),
                "harvest_year": Y, "lead": str(lead), "area": te["area"].to_numpy(),
                "log_yield": te["log_yield"].to_numpy(), "trend_log": trend_te,
                "pred_anom": pred, "p10_anom": lo, "p90_anom": hi, "prob_shortfall": prob,
            }))
        if verbose:
            print(f"  backtest year {Y}: train={len(tr):,} test={len(te):,}")
    bt = pd.concat(out, ignore_index=True)
    bt["obs_anom"] = bt["log_yield"] - bt["trend_log"]
    return bt


def _metrics(g: pd.DataFrame, thr: float) -> pd.Series:
    obs, pred = g["obs_anom"].to_numpy(), g["pred_anom"].to_numpy()
    mse_m, mse_t = np.mean((obs - pred) ** 2), np.mean(obs ** 2)
    y = np.exp(g["log_yield"]); yhat = np.exp(g["trend_log"] + pred); ytr = np.exp(g["trend_log"])
    ev = (obs < np.log1p(thr)).astype(int)
    r = {
        "n": len(g),
        "rmse_anom_model": np.sqrt(mse_m),
        "rmse_anom_trend": np.sqrt(mse_t),
        "skill_vs_trend": 1 - mse_m / mse_t if mse_t > 0 else np.nan,
        "corr_anom": np.corrcoef(obs, pred)[0, 1] if np.std(pred) > 0 else np.nan,
        "medape_yield_model": np.median(np.abs(yhat - y) / y),
        "medape_yield_trend": np.median(np.abs(ytr - y) / y),
        "r2_log_yield": 1 - np.sum((g["log_yield"] - g["trend_log"] - pred) ** 2)
        / np.sum((g["log_yield"] - g["log_yield"].mean()) ** 2),
        "interval80_coverage": np.mean((obs >= g["p10_anom"]) & (obs <= g["p90_anom"])),
        "shortfall_rate": ev.mean(),
    }
    if 0 < ev.mean() < 1:
        r["shortfall_auc"] = roc_auc_score(ev, g["prob_shortfall"])
        r["shortfall_brier"] = brier_score_loss(ev, g["prob_shortfall"])
        flag = g["prob_shortfall"].to_numpy() >= 0.5
        r["shortfall_precision@0.5"] = ev[flag].mean() if flag.any() else np.nan
        r["shortfall_recall@0.5"] = flag[ev == 1].mean()
    return pd.Series(r)


def national(bt: pd.DataFrame) -> pd.DataFrame:
    """Production-weighted national anomalies per country-year."""
    b = bt.assign(w=np.exp(bt["trend_log"]) * bt["area"].fillna(bt["area"].median()))
    def f(g):
        w = g["w"]
        return pd.Series({"obs_pct": (w * np.exp(g["obs_anom"])).sum() / w.sum() - 1,
                          "pred_pct": (w * np.exp(g["pred_anom"])).sum() / w.sum() - 1, "n_units": len(g)})
    return b.groupby(["lead", "country", "harvest_year"]).apply(f, include_groups=False).reset_index()


def _national_metrics(nat: pd.DataFrame, thr: float) -> pd.DataFrame:
    def f(g):
        o, p = g["obs_pct"].to_numpy(), g["pred_pct"].to_numpy()
        ev = o < thr
        r = {"n_country_years": len(g), "rmse_pct_model": np.sqrt(np.mean((o - p) ** 2)),
             "rmse_pct_trend": np.sqrt(np.mean(o ** 2)), "skill_vs_trend": 1 - np.mean((o - p) ** 2) / np.mean(o ** 2),
             "corr": np.corrcoef(o, p)[0, 1], "shortfall_years": int(ev.sum())}
        if 0 < ev.mean() < 1:
            r["shortfall_auc"] = roc_auc_score(ev, -p)
        return pd.Series(r)
    return nat.groupby("lead").apply(f, include_groups=False)


def evaluate(bt: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    thr = cfg.shortfall_threshold
    f = lambda keys: bt.groupby(keys).apply(lambda g: _metrics(g, thr), include_groups=False)
    nat = national(bt)
    return {
        "national": _national_metrics(nat, thr),
        "national_country_years": nat.set_index(["lead", "country", "harvest_year"]),
        "by_lead": f(["lead"]),
        "by_lead_country": f(["lead", "country"]),
        "by_lead_product": f(["lead", "product"]),
        "by_lead_year": f(["lead", "harvest_year"]),
    }


def calibrate_intervals(bt: pd.DataFrame, target: float = 0.80) -> dict:
    """Per-lead factor widening the quantile band to `target` backtest coverage.

    Raw bands run narrow because training targets use in-sample trends.
    """
    scales = {}
    for lead, g in bt.groupby("lead"):
        obs, p = g["obs_anom"].to_numpy(), g["pred_anom"].to_numpy()
        lo, hi = np.maximum(p - g["p10_anom"].to_numpy(), 1e-6), np.maximum(g["p90_anom"].to_numpy() - p, 1e-6)
        ratio = np.where(obs < p, (p - obs) / lo, (obs - p) / hi)   # scale needed to cover each case
        scales[str(lead)] = float(max(1.0, np.quantile(ratio, target)))
    return scales


def fit_final(labels, sf: SeasonFeatures, cfg: Config, leads=None, interval_scales=None) -> dict:
    leads = leads or cfg.leads
    cats = _categories(labels)
    trends = fit_trends(labels, cfg.min_train_years_for_trend)
    y = np.clip(labels["log_yield"].to_numpy() - trend_predict(labels, trends), -cfg.target_clip, cfg.target_clip)
    models = {}
    for lead in leads:
        X = design(labels, sf.matrix(lead), trends, labels, cats, cfg)
        models[str(lead)] = dict(_fit_set(X, y, cfg), columns=list(X.columns),
                                 interval_scale=(interval_scales or {}).get(str(lead), 1.0))
    return dict(models=models, trends=trends, cats=cats, leads=[str(l) for l in leads])


def make_forecast_records(labels: pd.DataFrame, as_of: str, cfg: Config) -> pd.DataFrame:
    """Series with a season in progress, or harvested but unreported, at as_of."""
    from .labels import add_season_window
    t = pd.Timestamp(as_of)
    as_of_idx = t.year * 12 + t.month - 1
    meta = labels.sort_values("harvest_year").groupby("series_id").tail(1).copy()
    meta["yr_off"] = meta["harvest_year"] - meta["planting_year"]
    rows = []
    for hy in (t.year - 1, t.year, t.year + 1):
        r = meta.copy()
        r["harvest_year"] = hy
        r["planting_year"] = hy - r["yr_off"]
        rows.append(r)
    fc = pd.concat(rows, ignore_index=True)
    for c in ("yield", "log_yield", "production"):
        fc[c] = np.nan
    fc = add_season_window(fc, cfg)
    harvest_idx = fc["start_idx"] + fc["n_months"]
    complete = as_of_idx - fc["start_idx"]
    keep = (complete >= 1) & (as_of_idx - harvest_idx <= 6)
    known = labels.set_index(["series_id", "harvest_year"]).index
    keep &= ~fc.set_index(["series_id", "harvest_year"]).index.isin(known)
    fc = fc[keep].copy()
    fc["months_complete"] = complete[keep]
    fc["as_of"] = t.strftime("%Y-%m-%d")
    fc["years_since_last_report"] = fc["harvest_year"] - fc["series_id"].map(labels.groupby("series_id")["harvest_year"].max())
    fc = fc.sort_values("start_idx").groupby("series_id").tail(1)
    return fc.reset_index(drop=True)


def _choose_lead(months_complete, n_months, leads):
    numeric = sorted(int(l) for l in leads if l != "end")
    if months_complete > n_months and "end" in leads:
        return "end"
    ok = [l for l in numeric if l <= months_complete]
    return str(ok[-1]) if ok else None


def forecast(final: dict, fc_rows: pd.DataFrame, monthly: pd.DataFrame, history: pd.DataFrame,
             cfg: Config) -> pd.DataFrame:
    sf = SeasonFeatures(fc_rows, monthly, cfg)
    rows = sf.labels
    rows["model_lead"] = [_choose_lead(m, n, final["leads"]) for m, n in zip(rows["months_complete"], rows["n_months"])]
    rows = rows[rows["model_lead"].notna()]
    out = []
    for lead, g in rows.groupby("model_lead"):
        m = final["models"][lead]
        X = design(g, sf.matrix(lead if lead == "end" else int(lead)), final["trends"], history, final["cats"], cfg)
        X = X[m["columns"]]
        pred, lo, hi, prob = _predict_set(m, X)
        g = g.copy()
        g["trend_log"] = trend_predict(g, final["trends"])
        g["pred_anom"], g["p10_anom"], g["p90_anom"], g["prob_shortfall"] = pred, lo, hi, prob
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else rows.iloc[:0]
