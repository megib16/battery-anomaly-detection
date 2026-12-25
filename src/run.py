"""Run the whole pipeline: load, clean, add faults, detect, evaluate.

Usage: python src/run.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the plot to a file, no window
import matplotlib.pyplot as plt
import pandas as pd

from data import load_all
from detectors import change_features, forest_flags, raw_features, zscore_flags
from evaluate import evaluate
from faults import split_trips

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def plot(results, path):
    """Share of fault events caught by each method, using the change features."""
    faults = ["spike", "drift", "stuck"]
    methods = [
        ("z-score, with changes", "z-score", "#2a78d6"),
        ("forest, with changes", "Isolation Forest", "#eb6834"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (column, label, color) in enumerate(methods):
        counts = [results.loc[f"{f}: events caught", column] for f in faults]
        share = [100 * int(c.split("/")[0]) / int(c.split("/")[1]) for c in counts]
        alarms = results.loc["false alarms per hour", column]
        x = [j + (i - 0.5) * 0.36 for j in range(len(faults))]
        bars = ax.bar(x, share, width=0.34, color=color,
                      label=f"{label} ({alarms} false alarms per hour)")
        ax.bar_label(bars, labels=counts, padding=2)
    ax.set_xticks(range(len(faults)), ["Voltage spike", "Temperature drift", "Stuck voltage"])
    ax.set_ylabel("Fault events caught [%]")
    ax.set_ylim(0, 112)
    ax.set_title("Fake faults caught on 14 test trips", pad=44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    train, test = split_trips(load_all())
    print(f"train trips: {len(train)} | test trips: {len(test)}")

    results = {}
    for name, detector in [("z-score", zscore_flags), ("forest", forest_flags)]:
        for kind, features in [("raw values", raw_features), ("with changes", change_features)]:
            flags = detector(train, test, features)
            results[f"{name}, {kind}"] = evaluate(test, flags)
    results = pd.DataFrame(results)
    print(results.to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "results.csv")
    plot(results, RESULTS_DIR / "detection.png")


if __name__ == "__main__":
    main()
