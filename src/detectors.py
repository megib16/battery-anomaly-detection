"""Features and the two anomaly detectors."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def raw_features(d):
    return d[["voltage", "current", "temp", "soc"]]


def change_features(d):
    """Raw values plus how they change over time (only past rows are used)."""
    f = raw_features(d).copy()
    f["voltage_step"] = d["voltage"].diff()  # jump since the last row
    f["voltage_flat"] = np.log(d["voltage"].rolling(50).std() + 0.001)  # very low = not moving (5 s)
    f["temp_change"] = d["temp"].diff(100)  # change over 10 s
    return f


def zscore_flags(train, test, features, share=0.005):
    """Flag rows where any feature is unusually far from the training mean.

    The threshold is set so that `share` of the training rows are flagged.
    Returns {trip name: True/False per row} for the test trips.
    """
    all_train = pd.concat([features(d) for d in train.values()])
    mean, std = all_train.mean(), all_train.std()

    def score(f):
        return ((f - mean) / std).abs().max(axis=1)

    threshold = score(all_train).quantile(1 - share)
    return {n: score(features(d)) > threshold for n, d in test.items()}


def forest_flags(train, test, features, share=0.005):
    """Isolation Forest with the same inputs and threshold rule as the z-score."""
    all_train = pd.concat([features(d) for d in train.values()]).dropna()
    model = IsolationForest(n_estimators=100, random_state=42).fit(all_train)

    def score(f):
        # the first rows of a trip have no "change" yet, so fill them with a typical value
        return pd.Series(-model.score_samples(f.fillna(all_train.median())), index=f.index)

    threshold = score(all_train).quantile(1 - share)
    return {n: score(features(d)) > threshold for n, d in test.items()}
