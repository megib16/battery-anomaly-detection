"""Split the trips and add fake faults to the test trips."""

import numpy as np


def add_faults(d, rng):
    """Return a copy of a trip with fake faults and a 'fault' label per row."""
    d = d.copy()
    d["voltage"] = d["voltage"].astype(float)
    d["temp"] = d["temp"].astype(float)
    d["fault"] = "none"
    third = len(d) // 3  # one fault type per third, so they never overlap
    if third <= 600:
        raise ValueError("trip too short for these faults")

    # 1. Spikes: 5 single rows jump by 10 to 20 V, up or down
    rows = rng.choice(third, 5, replace=False)
    d.loc[rows, "voltage"] += rng.choice([-1, 1], 5) * rng.uniform(10, 20, 5)
    d.loc[rows, "fault"] = "spike"

    # 2. Stuck sensor: voltage repeats one value for 30 s (300 rows)
    start = third + rng.integers(0, third - 300)
    end = start + 299  # .loc includes the end row
    d.loc[start:end, "voltage"] = d.loc[start, "voltage"]
    d.loc[start:end, "fault"] = "stuck"

    # 3. Drift: temperature slowly rises to 8 °C too high over 60 s (600 rows)
    start = 2 * third + rng.integers(0, third - 600)
    end = start + 599
    d.loc[start:end, "temp"] += np.linspace(0, 8, 600)
    d.loc[start:end, "fault"] = "drift"
    return d


def split_trips(trips, seed=42):
    """Set 6 A and 8 B trips aside for testing and add faults to them.

    Returns (train, test). The same seed gives the same result every run.
    """
    rng = np.random.default_rng(seed)
    a_trips = sorted(n for n in trips if n.startswith("TripA"))
    b_trips = sorted(n for n in trips if n.startswith("TripB"))
    test_names = [str(n) for n in rng.choice(a_trips, 6, replace=False)]
    test_names += [str(n) for n in rng.choice(b_trips, 8, replace=False)]

    train = {n: d for n, d in trips.items() if n not in test_names}
    test = {n: add_faults(trips[n], rng) for n in test_names}
    return train, test
