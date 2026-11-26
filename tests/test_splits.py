"""Leakage checks for the committed split files. Run: python -m pytest tests (from code/)."""
import os

import numpy as np
import pandas as pd
import pytest

from aq import paths

ROOT = paths.data()
if not os.path.exists(os.path.join(ROOT, paths.MANIFEST["2024"])):  # without the dataset the other tests still run
    pytest.skip("dataset not found (unpack it into data/ or set AQ_DATA)", allow_module_level=True)
M = pd.read_csv(os.path.join(ROOT, paths.MANIFEST["2024"]), dtype={"station": str})
M["d"] = pd.to_datetime(M["date"])


def load(name):
    s = pd.read_csv(os.path.join(ROOT, paths.SPLITS, f"{name}.csv"), keep_default_na=False)
    assert (s["name"].values == M["name"].values).all()
    return s


def min_gap_days(train_dates, held_dates):
    """Smallest |train date - held date| in days."""
    t = np.sort(pd.to_datetime(pd.Series(sorted(set(train_dates)))).values.astype("datetime64[D]").astype(int))
    h = np.sort(pd.to_datetime(pd.Series(sorted(set(held_dates)))).values.astype("datetime64[D]").astype(int))
    i = np.searchsorted(t, h)
    gaps = [min(abs(t[j] - x) for j in (k - 1, k) if 0 <= j < len(t)) for x, k in zip(h, i)]
    return min(gaps)


@pytest.mark.parametrize("fold", range(1, 7))
def test_month6(fold):
    s = load("month6")
    r = s[f"fold{fold}"]
    assert set(M.loc[r == "test", "month"]) == {fold, fold + 6}
    assert set(M.loc[r == "val", "month"]) == {{1: 4, 2: 11, 3: 6, 4: 1, 5: 8, 6: 3}[fold]}
    # no training day equal or adjacent to a test or validation day (all stations share the calendar)
    assert min_gap_days(M.loc[r == "train", "date"], M.loc[r != "train", "date"].where(r != "", None).dropna()) >= 2


def test_month6_each_frame_tested_once():
    s = load("month6")
    n_test = (s[[f"fold{k}" for k in range(1, 7)]] == "test").sum(axis=1)
    assert (n_test == 1).all()


def test_transfer():
    s = load("transfer")
    cols = [c for c in s.columns if c != "name"]
    assert len(cols) == 10
    assert ((s[cols] == "test").sum(axis=1) == 1).all()  # every frame tested exactly once
    for c in cols:
        st, half = c.split("_")
        r = s[c]
        test, train = M[r == "test"], M[r == "train"]
        assert set(test["station"]) == {st}
        assert st not in set(train["station"]) and st not in set(M.loc[r == "val", "station"])
        assert not set(test["month"] % 2) & set(train["month"] % 2)  # different halves
        assert min_gap_days(train["date"], test["date"]) >= 2
        assert min_gap_days(M.loc[r == "val", "date"], test["date"]) >= 2  # validation never touches test
        val_months = set(M.loc[r == "val", "month"])
        assert len(val_months) == 1 and not val_months & set(test["month"])  # one month, from the other half


def test_oyear():
    s = load("oyear")
    r = s["all2024"]
    assert set(M.loc[r == "val", "month"]) == {12}
    assert min_gap_days(M.loc[r == "train", "date"], M.loc[r == "val", "date"]) >= 2
