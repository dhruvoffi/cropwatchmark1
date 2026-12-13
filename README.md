# CropWatch

Forecasts of subnational cereal yields in sub-Saharan Africa from satellite and climate data, meant as an early-warning input for food security monitoring. Systems like WFP's HungerMap LIVE report current conditions; this tries to say something about the harvest before it comes in.

For about 750 admin areas in 25 countries, the model predicts how far the season's yield will land from its long-run trend, with an 80% interval and the probability of a shortfall of 15% or more. Forecasts are made 1, 3 and 5 months after planting and at harvest, and rolled up to national production.

**Dashboard:** https://dhruvmanojoffi.github.io/cropwatch/

## Results

Backtest over 2010-2023, where each year is predicted by a model trained only on earlier years:

| Forecast made | Skill over trend | Shortfall AUC | Median yield error |
|---|---|---|---|
| No satellite data (baseline) | 1.1% | 0.63 | 17.8% |
| 1 month after planting | 2.3% | 0.63 | 18.0% |
| 3 months | 4.2% | 0.64 | 18.0% |
| 5 months | 7.1% | 0.66 | 17.9% |
| At harvest | 7.4% | 0.66 | 17.7% |

Skill is the share of year-to-year yield variance explained beyond the trend. A trend-only forecast has a median error of 18.7%. Aggregated to national production the picture is better: 16% skill, and a correlation of 0.42 between predicted and actual anomalies.

Accuracy varies a lot by country. It is reasonable in Zimbabwe (34% skill), Niger, Malawi, Angola, South Africa, Senegal and Somalia (10-16%), mostly rain-fed systems where drought drives bad years. Elsewhere the model does not beat the trend by enough to be useful, so the dashboard only shows forecasts for those seven countries. The threshold is at least 10% skill and an AUC of 0.63 at harvest, with 100+ test records.

More detail in [docs/METHODS.md](https://github.com/dhruvoffi/cropwatchmark1/blob/main/METHODS.md).

## How it works

- **Labels:** subnational yields from [HarvestStat Africa](https://github.com/HarvestStat/HarvestStat-Africa) (FEWS NET data), maize, sorghum, millet, rice, wheat, teff and barley, rain-fed only.
- **Predictors:** monthly MODIS NDVI, EVI and land surface temperature, CHIRPS rainfall, and ERA5-Land temperature, soil moisture and evaporation, averaged over cropland in each area. Extracted in Google Earth Engine.
- **Target:** log yield minus each series' linear trend, with the trend fit on past years only.
- **Model:** LightGBM, pooled across countries and crops, with quantile models for the interval and a classifier for shortfalls. Data sources only enter a forecast once they'd actually be published (ERA5-Land lags about three months).

## Running it

The easiest route is Colab: open `notebooks/cropwatch.ipynb`, set your repo URL and Earth Engine project ID, and run it top to bottom. You need a Google Cloud project registered for [noncommercial Earth Engine use](https://code.earthengine.google.com/register).

Locally:

```bash
pip install -e .
python scripts/get_data.py          # HarvestStat yields and boundaries -> data/
```

Then export the predictors from Earth Engine (`cropwatch.gee_extract.export_all`, see the notebook), put the CSVs in `data/gee_exports/`, and run:

```bash
python scripts/run_pipeline.py      # add --quick for a short test run
```

Outputs go to `outputs/`: backtest predictions, metrics by lead, country and year, the trained models, current forecasts, and `cropwatch_dashboard.html`, a self-contained version of the dashboard.

Tests (`pytest -q`) run on fake predictors and check that the backtest shows no skill on pure noise and recovers a planted signal.

## Layout

```
src/cropwatch/
  config.py         settings
  labels.py         HarvestStat loading and trends
  gee_extract.py    Earth Engine feature export
  features.py       season alignment and anomalies
  model.py          backtest, training, forecasting
  risk.py           aggregation and dashboard output
scripts/            get_data.py, run_pipeline.py
notebooks/          Colab notebook
docs/               methods notes and the dashboard (GitHub Pages)
tests/
```

## Limitations

- HarvestStat's planting and harvest months are approximate, so some seasons are aligned to the wrong months.
- Admin-level yield statistics are themselves noisy estimates.
- Irrigated systems and pastoral livelihoods aren't covered.
- Yield is one input to food insecurity. Prices, conflict and access are outside the model.

## Data

HarvestStat Africa: Lee et al. (2025), *Scientific Data* 12, 690, CC-BY-4.0. MODIS (NASA LP DAAC), CHIRPS (UCSB Climate Hazards Center), ERA5-Land (ECMWF/Copernicus) and Copernicus Global Land Cover, accessed through Google Earth Engine.

## License

MIT
