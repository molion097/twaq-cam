import numpy as np
import pandas as pd
import pytest

from aq import random_split as RS


def _frames():
    """One station, 07:00 to 17:00 on two days; label = hour + 100 * (day - 1)."""
    rows = []
    for day in (1, 2):
        for h in range(7, 18):
            ts = pd.Timestamp(f"2024-01-0{day} {h:02d}:00")
            rows.append({"name": f"037_{day}_{h}", "station": "037", "timestamp": ts, "pm25": h + 100 * (day - 1)})
    return pd.DataFrame(rows)


def test_coverage_and_nearest_copy():
    m = _frames()
    role = {n: "train" for n in m["name"]}
    # test frames: day 1 09:00 (train at 08 and 10: tie -> mean), day 1 13:00 with 12 and 14 held out as val (gap 2 h
    # both sides -> mean of 11 and 15), day 2 07:00 (only a later train frame, 08:00), day 1 17:00 (previous 16:00)
    for n in ("037_1_9", "037_1_13", "037_2_7", "037_1_17"):
        role[n] = "test"
    for n in ("037_1_12", "037_1_14"):
        role[n] = "val"
    split = pd.DataFrame({"name": list(role), "orig": list(role.values())})
    r = RS.analyse(m, split, "pm25")
    assert r["roles"] == {"train": 16, "val": 2, "test": 4}
    assert r["coverage_within_1h"] == {"n": 3, "n_test": 4, "pct": 75.0}
    test = m[m["name"].isin(["037_1_9", "037_1_13", "037_2_7", "037_1_17"])].reset_index(drop=True)
    p = RS.nearest_copy(test, m[split["orig"].to_numpy() == "train"], "pm25").set_index("name")
    assert p.loc["037_1_9", "pred"] == 9.0 and p.loc["037_1_13", "pred"] == 13.0  # (8+10)/2, (11+15)/2
    assert p.loc["037_2_7", "pred"] == 108.0 and p.loc["037_1_17", "pred"] == 16.0
    assert p.loc["037_1_13", "gap_h"] == 2.0 and not p.loc["037_1_13", "within_1h"]
    err = np.array([0.0, 0.0, 107.0 - 108.0, 17.0 - 16.0])
    assert r["nearest"]["rmse"] == pytest.approx(np.sqrt(np.mean(err ** 2)))
    assert r["nearest"]["n"] == 4


def test_frames_must_be_on_the_hour(tmp_path):
    m = _frames()
    m.loc[0, "timestamp"] = pd.Timestamp("2024-01-01 07:30")
    m.to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(AssertionError):
        RS.load_manifest(str(tmp_path / "m.csv"))
