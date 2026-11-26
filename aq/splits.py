"""Split definitions (written to CSV once and committed before any training).

Each scheme is a wide CSV: one row per frame (`name`), one column per fold with the role of that frame in that fold:
"train", "val", "test" or "" (not used in that fold, e.g. a buffer day).

month6   Month-blocked 6-fold CV on 2024. Fold k (1..6) tests months {k, k+6}; validation = one whole month that
         alternates between seasons (folds 1-6: Apr, Nov, Jun, Jan, Aug, Mar) so early stopping also sees the
         high-pollution season; every other month is training. One buffer day on each side of every test and
         validation block is removed from training (a day adjacent to a held-out block is never trained on).
transfer Station + time blocked transfer: for station s and half h (H1 = odd months, H2 = even months), test = station
         s in half h; train = the other four stations in the other half; validation = one month of that other half
         (other stations; the month rotates through the seasons by station, TRANSFER_VAL). Training and validation
         drop the first and last day of each of their months, so no training or validation day touches a test day.
         10 folds; every frame is tested exactly once.
oyear    Out-of-year: train on all 2024 except validation month 12 (and its buffer day); test frames come from the
         separate 2025-26 manifest.
random_<target>  The earlier random frame-level split of that label set (the inflation reference only).
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import STATIONS, paths


def _buffer_mask(dates: pd.Series, held_dates: set) -> np.ndarray:
    """True for dates within one day of any held-out date (but not held-out dates themselves)."""
    held = pd.to_datetime(sorted(held_dates))
    near = set(held - pd.Timedelta(days=1)) | set(held + pd.Timedelta(days=1))
    d = pd.to_datetime(dates)
    return d.isin(near).to_numpy() & ~d.isin(held).to_numpy()


MONTH6_VAL = {1: 4, 2: 11, 3: 6, 4: 1, 5: 8, 6: 3}  # alternating seasons, never a test month of that fold
# transfer: H1 tests odd months, so validation is an even month; H2 the reverse. Rotated by station so that early
# stopping sees winter, spring, summer and autumn across folds (a fixed Jul/Aug month never saw the polluted season).
TRANSFER_VAL = {"H1": {"037": 12, "041": 2, "049": 4, "052": 10, "075": 8},
                "H2": {"037": 1, "041": 11, "049": 3, "052": 9, "075": 7}}


def month6(m: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"name": m["name"]})
    for k in range(1, 7):
        test_months, val_month = {k, k + 6}, MONTH6_VAL[k]
        assert val_month not in test_months
        role = np.where(m["month"].isin(test_months), "test", np.where(m["month"] == val_month, "val", "train"))
        held = set(m.loc[role != "train", "date"])
        role = np.where((role == "train") & _buffer_mask(m["date"], held), "", role)
        out[f"fold{k}"] = role
    return out


def transfer(m: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"name": m["name"]})
    odd = m["month"] % 2 == 1
    for s in STATIONS:
        for h, in_half in (("H1", odd), ("H2", ~odd)):
            val_month = TRANSFER_VAL[h][s]  # a month of the other half, rotating through the seasons by station
            is_test = (m["station"] == s) & in_half
            is_other = (m["station"] != s) & ~in_half
            role = np.where(is_test, "test", np.where(is_other & (m["month"] == val_month), "val",
                                                       np.where(is_other, "train", "")))
            # drop the first and last day of every training and validation month: they touch a test-half month
            d = pd.to_datetime(m["date"])
            edge = d.dt.is_month_start | d.dt.is_month_end
            role = np.where(np.isin(role, ["train", "val"]) & edge.to_numpy(), "", role)
            # and the buffer around the validation month
            held_val = set(m.loc[role == "val", "date"])
            role = np.where((role == "train") & _buffer_mask(m["date"], held_val), "", role)
            out[f"{s}_{h}"] = role
    return out


def oyear(m: pd.DataFrame) -> pd.DataFrame:
    role = np.where(m["month"] == 12, "val", "train")
    held = set(m.loc[role == "val", "date"])
    role = np.where((role == "train") & _buffer_mask(m["date"], held), "", role)
    return pd.DataFrame({"name": m["name"], "all2024": role})


def random_split(m: pd.DataFrame, target: str) -> pd.DataFrame:
    col = m[f"old_split_{target}"].fillna("")
    return pd.DataFrame({"name": m["name"], "orig": col})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=paths.data(paths.MANIFEST["2024"]))
    ap.add_argument("--out", default=paths.data(paths.SPLITS))
    a = ap.parse_args()
    m = pd.read_csv(a.manifest, dtype={"station": str})
    os.makedirs(a.out, exist_ok=True)
    schemes = {"month6": month6(m), "transfer": transfer(m), "oyear": oyear(m)}
    for t in ("pm25", "pm10", "aqi"):
        schemes[f"random_{t}"] = random_split(m, t)
    for name, df in schemes.items():
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        counts = {c: df[c].value_counts().to_dict() for c in df.columns if c != "name"}
        print(name, counts)


if __name__ == "__main__":
    main()
