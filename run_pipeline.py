"""Backtest, train, forecast and write outputs.

    python scripts/run_pipeline.py [--as-of 2026-12-01] [--quick] [--synthetic]
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cropwatch import (Config, load_harveststat, observed_anomalies, load_monthly, SeasonFeatures,  # noqa: E402
                       backtest, evaluate, calibrate_intervals, fit_final, make_forecast_records,
                       forecast, build_dashboard_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="forecast date YYYY-MM-DD (default: latest month in features)")
    ap.add_argument("--synthetic", action="store_true", help="fake predictors, for testing")
    ap.add_argument("--quick", action="store_true", help="3 backtest years, fewer trees")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    cfg = Config(out_dir=args.out)
    if args.quick:
        cfg.test_years = (2012, 2016, 2020)
        cfg.lgbm_params["n_estimators"] = 150
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 labels")
    labels = load_harveststat(cfg)
    print(f"    {len(labels):,} records, {labels.series_id.nunique():,} series, "
          f"{labels.fnid.nunique():,} units, {labels.country.nunique()} countries")

    print("2/6 predictors")
    if args.synthetic:
        from cropwatch.synthetic import synthetic_monthly
        monthly = synthetic_monthly(labels, cfg, signal=0.8)
        source = "synthetic-test"
    else:
        monthly = load_monthly(cfg.features_dir, cfg.variables)
        source = "model"
    sf = SeasonFeatures(labels, monthly, cfg)

    print("3/6 forward-chaining backtest")
    bt = backtest(labels, sf, cfg)
    scales = calibrate_intervals(bt)
    for k, s in scales.items():
        m = bt["lead"] == k
        p = bt.loc[m, "pred_anom"]
        bt.loc[m, "p10_anom"] = p - s * (p - bt.loc[m, "p10_anom"])
        bt.loc[m, "p90_anom"] = p + s * (bt.loc[m, "p90_anom"] - p)
    ev = evaluate(bt, cfg)
    bt.to_csv(cfg.out_dir / "backtest_predictions.csv", index=False)
    for name, df in ev.items():
        df.round(4).to_csv(cfg.out_dir / f"metrics_{name}.csv")
    print(ev["by_lead"][["n", "skill_vs_trend", "corr_anom", "medape_yield_model", "medape_yield_trend",
                         "interval80_coverage", "shortfall_auc"]].round(3).to_string())

    print("    national production anomalies:")
    print(ev["national"].round(3).to_string())

    print("4/6 final models")
    final = fit_final(labels, sf, cfg, interval_scales=scales)
    joblib.dump(final, cfg.out_dir / "models.joblib")

    print("5/6 forecast")
    as_of = args.as_of or f"{int(monthly.year.max())}-{int(monthly[monthly.year == monthly.year.max()].month.max()):02d}-01"
    fc_rows = make_forecast_records(labels, as_of, cfg)
    fc = forecast(final, fc_rows, monthly, labels, cfg)
    fc.to_csv(cfg.out_dir / "forecast_records.csv", index=False)
    print(f"    as of {as_of}: {len(fc):,} season forecasts in {fc.fnid.nunique() if len(fc) else 0} units")

    print("6/6 dashboard data")
    lead_end = ev["by_lead"].loc["end"]
    metrics = {k: (None if v != v else round(float(v), 4)) for k, v in lead_end.items()}
    metrics["national"] = {str(i): {k: round(float(v), 4) for k, v in r.items() if v == v}
                           for i, r in ev["national"].iterrows()}
    metrics["by_lead"] = {str(i): {k: round(float(v), 4) for k, v in r.items() if v == v}
                          for i, r in ev["by_lead"].iterrows()}
    bc = ev["by_lead_country"].reset_index()
    bc = bc[bc["lead"].astype(str) == "end"]
    metrics["by_country"] = {r.country: {"n": int(r.n), "skill": round(float(r.skill_vs_trend), 4),
                                         "auc": None if r.shortfall_auc != r.shortfall_auc else round(float(r.shortfall_auc), 4)}
                             for r in bc.itertuples()}
    metrics["trusted_countries"] = sorted(
        c for c, m in metrics["by_country"].items()
        if m["n"] >= cfg.trust_min_records and m["skill"] >= cfg.trust_min_skill and (m["auc"] or 0) >= cfg.trust_min_auc)
    print("    reliable countries:", ", ".join(metrics["trusted_countries"]) or "none")
    gdf = gpd.read_file(cfg.boundaries_gpkg)
    dash = build_dashboard_data(gdf, observed_anomalies(labels), cfg, backtest=bt, forecast=fc, metrics=metrics,
                                source=source, path=cfg.out_dir / "dashboard_data.json")
    from cropwatch.risk import write_standalone_dashboard
    write_standalone_dashboard(dash, cfg.out_dir / "cropwatch_dashboard.html")
    print("    dashboard ->", cfg.out_dir / "cropwatch_dashboard.html")
    (cfg.out_dir / "run_summary.json").write_text(json.dumps(
        {"as_of": as_of, "source": source, "interval_scales": scales, "metrics_end_of_season": metrics}, indent=2))
    print(f"done -> {cfg.out_dir}/")


if __name__ == "__main__":
    main()
