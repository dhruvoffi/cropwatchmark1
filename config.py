"""Run settings."""
from dataclasses import dataclass, field
from pathlib import Path


# Months each source lags real time. Month k of a variable is only used at lead L
# if k <= L - latency, so backtests never use data that wouldn't exist yet.
VARIABLE_LATENCY = {
    "ndvi": 0,        # MODIS MOD13Q1, ~1 week latency
    "evi": 0,
    "lst_day": 0,     # MODIS MOD11A2
    "precip": 0,      # CHIRPS (preliminary within days, final ~3 weeks)
    "rain_days": 0,
    "t2m": 3,         # ERA5-Land monthly, ~2-3 months behind
    "t2m_max": 3,
    "swvl1": 3,
    "pet": 3,
    "aet": 3,
}

# Direction of the "bad" signal, used for min/max season summaries
LOW_IS_BAD = {"ndvi", "evi", "precip", "rain_days", "swvl1", "aet"}
HIGH_IS_BAD = {"lst_day", "t2m", "t2m_max", "pet"}


@dataclass
class Config:
    # paths
    harveststat_csv: Path = Path("data/hvstat_africa_data_v1.2.csv")
    boundaries_gpkg: Path = Path("data/hvstat_africa_boundary_v1.2.gpkg")
    features_dir: Path = Path("data/gee_exports")      # CSVs exported from Earth Engine
    out_dir: Path = Path("outputs")

    # labels
    products: tuple = ("Maize", "Sorghum", "Millet", "Rice", "Wheat", "Teff", "Barley")
    min_harvest_year: int = 2001          # MODIS starts Feb 2000
    min_years_per_series: int = 8         # need enough history to fit a trend
    drop_irrigated: bool = True           # satellite signal is weak for irrigated yields
    keep_qc_flags: tuple = (0,)           # 0 = clean, 1 = outlier, 2 = low variance
    yield_range: tuple = (0.05, 15.0)     # t/ha plausibility bounds for cereals
    max_log_dev_from_median: float = 2.3  # drop records >10x off the series median (entry errors)

    # features
    variables: tuple = tuple(VARIABLE_LATENCY)
    pre_season_months: int = 2            # months before planting included (antecedent rain / soil moisture)
    max_season_months: int = 9            # cap on months from planting to harvest
    climatology_years: tuple = (2001, 2020)  # fixed baseline for z-score anomalies

    # model
    # Forecast leads in months after planting. "end" = at harvest month.
    leads: tuple = (1, 3, 5, "end")
    test_years: tuple = tuple(range(2010, 2024))  # forward-chaining backtest years
    min_train_years_for_trend: int = 5
    target_clip: float = 1.2              # clip |log anomaly| for training robustness
    shortfall_threshold: float = -0.15    # yield >= 15% below trend counts as a shortfall
    use_lag_anomaly: bool = True          # previous season's anomaly as a feature
    lgbm_params: dict = field(default_factory=lambda: dict(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
        verbose=-1, n_jobs=-1,
    ))
    random_state: int = 42

    # which countries are reliable enough to show forecasts for
    trust_min_skill: float = 0.10         # at-harvest skill over trend in the backtest
    trust_min_auc: float = 0.63           # at-harvest shortfall AUC
    trust_min_records: int = 100          # backtest records needed to judge a country

    # risk classes (percent change vs trend)
    risk_bins: tuple = (-1.0, -0.25, -0.10, 0.10, 10.0)
    risk_labels: tuple = ("Severe shortfall", "Moderate shortfall", "Near normal", "Above normal")

    def __post_init__(self):
        for name in ("harveststat_csv", "boundaries_gpkg", "features_dir", "out_dir"):
            setattr(self, name, Path(getattr(self, name)))
