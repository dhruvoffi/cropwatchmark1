"""Monthly predictors per admin unit, computed in Earth Engine and exported to Drive.

Each CSV row is (fnid, year, month) with a cropland-weighted mean per variable and a
plain area mean (<var>_all) as fallback where little cropland is mapped.
"""
from __future__ import annotations

import json

import ee

MODIS_VI = "MODIS/061/MOD13Q1"           # 16-day NDVI/EVI, 250 m, 2000-
MODIS_LST = "MODIS/061/MOD11A2"          # 8-day land surface temp, 1 km, 2000-
CHIRPS = "UCSB-CHG/CHIRPS/DAILY"         # daily rainfall, ~5 km, 1981-
ERA5L = "ECMWF/ERA5_LAND/MONTHLY_AGGR"   # monthly reanalysis, ~11 km, 1950-
CROPFRAC = "COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019"  # cropland cover fraction

BANDS = ["ndvi", "evi", "lst_day", "precip", "rain_days", "t2m", "t2m_max", "swvl1", "pet", "aet"]


def init(project: str):
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def cropland_weight(min_fraction: float = 0.10) -> ee.Image:
    """Cropland fraction as pixel weight, masked below min_fraction."""
    frac = ee.Image(CROPFRAC).select("crops-coverfraction").divide(100)
    return frac.updateMask(frac.gte(min_fraction))


def _empty(names):
    return ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image(0))


def _safe_mean(col: ee.ImageCollection, names) -> ee.Image:
    return ee.Image(ee.Algorithms.If(col.size().gt(0), col.mean().rename(names), _empty(names)))


def monthly_image(start: ee.Date) -> ee.Image:
    start = ee.Date(start)
    end = start.advance(1, "month")

    vi = ee.ImageCollection(MODIS_VI).filterDate(start, end).map(
        lambda im: im.select(["NDVI", "EVI"]).multiply(0.0001)
        .updateMask(im.select("SummaryQA").lte(1))
    )
    vi = _safe_mean(vi, ["ndvi", "evi"])

    lst = ee.ImageCollection(MODIS_LST).filterDate(start, end).map(
        lambda im: im.select("LST_Day_1km").multiply(0.02).subtract(273.15)
        .updateMask(im.select("QC_Day").bitwiseAnd(3).lte(1))
    )
    lst = _safe_mean(lst, ["lst_day"])

    ch = ee.ImageCollection(CHIRPS).filterDate(start, end).select("precipitation")
    precip = ee.Image(ee.Algorithms.If(ch.size().gt(0), ch.sum().rename("precip"), _empty(["precip"])))
    rdays = ee.Image(ee.Algorithms.If(
        ch.size().gt(0), ch.map(lambda im: im.gt(1)).sum().rename("rain_days"), _empty(["rain_days"])))

    era = ee.ImageCollection(ERA5L).filterDate(start, end)
    era_bands = ["temperature_2m", "temperature_2m_max", "volumetric_soil_water_layer_1",
                 "potential_evaporation_sum", "total_evaporation_sum"]
    era_img = ee.Image(ee.Algorithms.If(
        era.size().gt(0),
        era.first().select(era_bands).rename(["t2m", "t2m_max", "swvl1", "pet", "aet"]),
        _empty(["t2m", "t2m_max", "swvl1", "pet", "aet"]),
    ))
    # K to C; ERA5 evaporation is negative metres, flip to positive mm
    era_img = era_img.addBands(era_img.select(["t2m", "t2m_max"]).subtract(273.15), overwrite=True)
    era_img = era_img.addBands(era_img.select(["pet", "aet"]).multiply(-1000), overwrite=True)

    return (vi.addBands(lst).addBands(precip).addBands(rdays).addBands(era_img)
            .select(BANDS).set("system:time_start", start.millis()))


def _reduce_month(img: ee.Image, fc: ee.FeatureCollection, weight: ee.Image, scale: int):
    date = ee.Date(img.get("system:time_start"))
    weighted = img.updateMask(weight)                     # mean reducer is mask-weighted
    both = weighted.addBands(img.rename([b + "_all" for b in BANDS]))
    red = both.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale, tileScale=4)
    return red.map(lambda f: ee.Feature(None, f.toDictionary())
                   .set({"year": date.get("year"), "month": date.get("month")}))


def units_from_geodataframe(gdf, simplify_deg: float = 0.005) -> ee.FeatureCollection:
    """Client-side upload; keep it to a few dozen units per call."""
    g = gdf[["fnid", "geometry"]].copy()
    g["geometry"] = g.geometry.simplify(simplify_deg, preserve_topology=True)
    return ee.FeatureCollection(json.loads(g.to_json()))


def export_country(fc: ee.FeatureCollection, country_code: str, years: range,
                   drive_folder: str = "cropwatch_exports", scale: int = 1000,
                   years_per_task: int = 6, start=True):
    """Queue Drive exports for a set of units, one task per block of years."""
    weight = cropland_weight()
    tasks = []
    yrs = list(years)
    for i in range(0, len(yrs), years_per_task):
        block = yrs[i:i + years_per_task]
        months = ee.List([ee.Date.fromYMD(y, m, 1) for y in block for m in range(1, 13)])
        col = ee.FeatureCollection(months.map(
            lambda d: _reduce_month(monthly_image(ee.Date(d)), fc, weight, scale))).flatten()
        name = f"cw_{country_code}_{block[0]}_{block[-1]}"
        task = ee.batch.Export.table.toDrive(
            collection=col, description=name, folder=drive_folder, fileNamePrefix=name,
            fileFormat="CSV", selectors=["fnid", "year", "month"] + BANDS + [b + "_all" for b in BANDS])
        if start:
            task.start()
        tasks.append(task)
    return tasks


def export_all(gdf, years=range(2000, 2027), asset_id: str | None = None, units_per_chunk: int = 40, **kw):
    """Queue exports for all countries, chunked to keep requests small."""
    tasks = []
    for cc, sub in gdf.groupby("country_code"):
        sub = sub.sort_values("fnid")
        for i in range(0, len(sub), units_per_chunk):
            part = sub.iloc[i:i + units_per_chunk]
            tag = f"{cc}{i // units_per_chunk:02d}"
            if asset_id:
                fc = ee.FeatureCollection(asset_id).filter(ee.Filter.inList("fnid", part["fnid"].tolist()))
            else:
                fc = units_from_geodataframe(part)
            tasks += export_country(fc, tag, years, **kw)
    return tasks


# Sentinel-2 (10 m, 2017-) for recent detail. Too short a record for training.

def sentinel2_ndvi_monthly(start: ee.Date, region: ee.Geometry) -> ee.Image:
    """Monthly median NDVI, Cloud Score+ masked."""
    start = ee.Date(start)
    end = start.advance(1, "month")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
          .filterDate(start, end).linkCollection(cs, ["cs_cdf"])
          .map(lambda im: im.updateMask(im.select("cs_cdf").gte(0.6))))
    return s2.map(lambda im: im.normalizedDifference(["B8", "B4"]).rename("ndvi")).median()
