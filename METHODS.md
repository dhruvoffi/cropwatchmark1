# Methods

## Labels

Yields come from HarvestStat Africa v1.2, which harmonises FEWS NET subnational crop statistics across boundary changes. I keep maize, sorghum, millet, rice, wheat, teff and barley from 2001 onward (MODIS starts in 2000), drop irrigated systems and anything HarvestStat flags, keep yields between 0.05 and 15 t/ha, and drop records more than 10x away from their series median, which are almost always entry errors. A series is one area, crop, season and production system; series need at least 8 years. That leaves about 40,500 records in 2,650 series across 755 areas.

The prediction target is the log yield minus a linear trend fit per series. The trend is refit inside the backtest using only earlier years, slopes are capped at 6% a year, and the trend is held flat more than three years past a series' last observation so stale series don't extrapolate wildly.

## Predictors

| Variable | Source | Resolution | Lag |
|---|---|---|---|
| NDVI, EVI | MODIS MOD13Q1 | 250 m, 16-day | ~1 week |
| Daytime land surface temperature | MODIS MOD11A2 | 1 km, 8-day | ~1 week |
| Rainfall, rainy days | CHIRPS daily | ~5 km | days to 3 weeks |
| Air temperature (mean, max), soil moisture, potential and actual evaporation | ERA5-Land monthly | ~11 km | ~3 months |

Each variable is averaged over each area every month, weighted by cropland fraction from Copernicus Global Land Cover (2019, 100 m), with an unweighted mean as fallback where little cropland is mapped.

MODIS is the core imagery because yield anomalies need a long record from one sensor. Sentinel-2 only goes back to about 2017, which gives too few seasons per area, and Landsat's 16-day revisit loses most growing-season scenes to cloud. There is a Sentinel-2 helper in `gee_extract.py` for recent, higher-resolution maps.

## Features

Each record's months are laid out from two months before planting to the harvest month, using the crop calendar in HarvestStat. Values become z-scores against that area's 2001-2020 mean for the same calendar month. On top of the monthly values there are season summaries (mean, minimum or maximum z, peak NDVI, rainfall as a ratio of normal), plus crop, country, season, the series' historical variability, and last season's anomaly.

For a forecast at lead L, month k of a variable is only used if k <= L - latency, so ERA5-Land is held back three months. This is applied in training too, so the model never learns from inputs it wouldn't have at forecast time.

## Model

LightGBM, one model per lead (1, 3 and 5 months after planting, and at harvest), pooled across all countries and crops:

- point forecast with Huber loss on the clipped anomaly
- 10th and 90th percentile quantile models
- a classifier for shortfalls of 15% or more below trend

The quantile band comes out too narrow, because training anomalies are computed from in-sample trends, so it is widened per lead until backtest coverage is 80%.

## Evaluation

Forward-chaining backtest: for each year from 2010 to 2023, train on all earlier years and predict that year. Two sanity checks run as tests on fake predictors. With pure noise, skill over trend must stay near zero. With a planted signal, skill must appear and grow with lead time.

Results at harvest, all countries pooled:

| | Model | Labels only |
|---|---|---|
| Skill over trend | 7.4% | 1.1% |
| Shortfall AUC | 0.66 | 0.63 |
| Median yield error | 17.7% | 17.8% |
| 80% interval coverage | 80% | 67% |

Skill grows with lead time (2.3%, 4.2%, 7.1%, 7.4%), which is what you'd expect if the satellite data carries real information about the crop rather than leaking the answer.

At national level (production-weighted across areas), skill is 16% and the correlation between predicted and actual anomalies is 0.42.

By country at harvest:

| Country | Test records | Skill | AUC |
|---|---|---|---|
| Zimbabwe | 286 | 33.9% | 0.77 |
| Niger | 1,058 | 16.2% | 0.67 |
| Malawi | 1,159 | 14.4% | 0.71 |
| Angola | 277 | 12.3% | 0.67 |
| South Africa | 391 | 11.5% | 0.66 |
| Senegal | 728 | 10.9% | 0.66 |
| Somalia | 1,598 | 10.1% | 0.64 |
| Sudan | 518 | 9.6% | 0.60 |
| Ethiopia | 2,831 | 8.3% | 0.64 |
| Nigeria | 1,503 | 7.3% | 0.69 |
| Chad | 581 | 6.6% | 0.53 |
| Burkina Faso | 1,524 | 5.2% | 0.59 |
| Mauritania | 176 | 5.1% | 0.65 |
| Zambia | 1,681 | 4.5% | 0.59 |
| Benin | 2,755 | 4.5% | 0.62 |
| Ghana | 309 | 4.0% | 0.63 |
| Kenya | 1,429 | 3.2% | 0.61 |
| Lesotho | 269 | 3.0% | 0.55 |
| Togo | 343 | 2.0% | 0.58 |
| Mali | 364 | 1.9% | 0.65 |
| Tanzania | 404 | -1.2% | 0.64 |
| Mozambique | 349 | -3.2% | 0.57 |
| Madagascar | 45 | -29.7% | 0.57 |
| South Sudan | 3 | n/a | n/a |

Only countries with at least 10% skill, an AUC of 0.63 or more and 100+ test records get forecasts on the dashboard. The thresholds live in `config.py` and the list is recomputed on every run.

## Things to try next

- Detect planting and peak dates from the NDVI curve instead of relying on the approximate HarvestStat calendar.
- Add drought-specific predictors: water balance (rain minus potential evaporation), longest dry spell, hot days, and ENSO indices for earlier lead times in southern Africa.
- Fit separate models for southern Africa, the Sahel and East Africa.
- Add FAOSTAT national yields to cover Afghanistan, Yemen, Haiti and Central America.
