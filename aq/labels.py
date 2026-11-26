"""Class bands for hourly values.

MOENV AQI indicator table (airtw.moenv.gov.tw/ENG/Information/Standard/AirQualityIndicator.aspx, read 2026-11-22):
  PM2.5 (µg/m³): Good 0.0-12.4, Moderate 12.5-30.4, USG 30.5-50.4, Unhealthy 50.5-125.4, Very Unhealthy 125.5-225.4
  PM10  (µg/m³): Good 0-30, Moderate 31-75, USG 76-190, Unhealthy 191-354, Very Unhealthy 355-424
  AQI          : Good 0-50, Moderate 51-100, USG 101-150, Unhealthy 151-200, Very Unhealthy 201-300
MOENV defines the daily categories on 24-h means; here the same bands are applied to hourly values (stated in the
paper as a convention). A value equal to an upper bound belongs to the lower class.

Classes with fewer than MIN_CLASS_FRAMES frames in the 2024 data are merged into the next lower class (rule fixed
before training): PM2.5 Very Unhealthy -> Unhealthy, PM10 Unhealthy -> USG.
"""
import numpy as np

MIN_CLASS_FRAMES = 100

# Upper bounds of each class (inclusive), lowest class first, before merging.
UPPER = {
    "pm25": (12.4, 30.4, 50.4, 125.4, np.inf),
    "pm10": (30.0, 75.0, 190.0, 354.0, np.inf),
    "aqi": (50.0, 100.0, 150.0, 200.0, np.inf),
}
NAMES = ("Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy+")

# Number of classes kept after the merge rule (derived from 2024 counts; see class_counts()).
N_CLASSES = {"pm25": 4, "pm10": 3, "aqi": 4}


def to_class(target: str, values) -> np.ndarray:
    """Map values to class indices with the merge rule applied (top classes folded into the last kept class)."""
    v = np.asarray(values, dtype=float)
    bounds = np.asarray(UPPER[target][:-1])
    cls = np.searchsorted(bounds, v, side="left")  # v <= bound -> that class
    cls = np.minimum(cls, N_CLASSES[target] - 1)
    cls = np.where(np.isnan(v), -1, cls)
    return cls.astype(np.int64)


MERGED = {"pm25": True, "pm10": True, "aqi": False}  # whether higher bands were folded into the last class


def class_names(target: str):
    names = list(NAMES[: N_CLASSES[target]])
    if MERGED[target]:
        names[-1] = names[-1] + "+"
    return names


def class_counts(target: str, values) -> np.ndarray:
    """Counts before merging, to justify N_CLASSES with MIN_CLASS_FRAMES."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    raw = np.searchsorted(np.asarray(UPPER[target][:-1]), v, side="left")
    return np.bincount(raw, minlength=len(UPPER[target]))
