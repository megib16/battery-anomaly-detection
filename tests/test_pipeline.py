"""Tests on small made-up data, so they run without the real trip files."""

import numpy as np
import pandas as pd

from data import COLUMNS, clean_trip
from evaluate import evaluate
from faults import add_faults


def make_trip(rows=3000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "time": np.arange(rows) / 10,
        "voltage": rng.normal(380, 2, rows),
        "current": rng.normal(0, 20, rows),
        "temp": np.full(rows, 20),
        "soc": np.linspace(80, 70, rows),
    })


def test_clean_trip_drops_missing_and_zero_soc(tmp_path):
    d = make_trip(5)
    d.loc[1, "soc"] = np.nan
    d.loc[4, "soc"] = 0
    path = tmp_path / "TripA01.csv"
    d.rename(columns=COLUMNS).to_csv(path, sep=";", index=False, encoding="latin1")

    cleaned, dropped = clean_trip(path)

    assert dropped == 2
    assert len(cleaned) == 3
    assert cleaned.isna().sum().sum() == 0
    assert (cleaned["soc"] > 0).all()


def test_add_faults_keeps_original_and_labels_every_change():
    original = make_trip()
    before = original.copy()

    faulty = add_faults(original, np.random.default_rng(1))

    pd.testing.assert_frame_equal(original, before)
    changed = (faulty["voltage"] != original["voltage"]) | (faulty["temp"] != original["temp"])
    assert (faulty.loc[changed, "fault"] != "none").all()
    assert faulty["fault"].value_counts().to_dict() == {
        "none": 3000 - 905, "drift": 600, "stuck": 300, "spike": 5}


def test_evaluate_counts_events_and_false_alarms():
    fault = ["none"] * 36000
    fault[100] = "spike"           # will be caught
    fault[200:210] = ["stuck"] * 10  # will be missed
    flag = pd.Series(False, index=range(36000))
    flag[100] = True
    flag[105] = True               # within 1 s after the spike: ignored
    flag[1000:1003] = True         # one false alarm, three rows long
    flag[2000] = True              # a second false alarm

    result = evaluate({"t": pd.DataFrame({"fault": fault})}, {"t": flag})

    assert result["spike: events caught"] == "1/1"
    assert result["stuck: events caught"] == "0/1"
    assert result["false alarms per hour"] == 2.0
