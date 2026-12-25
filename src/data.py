"""Load and clean the trip files."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# our short name -> column name in the CSV files
COLUMNS = {
    "time": "Time [s]",
    "voltage": "Battery Voltage [V]",
    "current": "Battery Current [A]",
    "temp": "Battery Temperature [°C]",
    "soc": "SoC [%]",
}


def load_trip(path):
    """Read one trip and keep only the columns we use."""
    raw = pd.read_csv(path, sep=";", encoding="latin1")
    d = raw[list(COLUMNS.values())].copy()
    d.columns = list(COLUMNS.keys())
    return d


def clean_trip(path):
    """Load one trip and remove the rows without a real SoC reading.

    Returns the cleaned table and the number of rows dropped.
    """
    d = load_trip(path)
    before = len(d)
    # A SoC of 0 is not a real reading here, so treat it as missing
    d["soc"] = d["soc"].replace(0, float("nan"))
    # Drop those rows instead of inventing values for them
    d = d.dropna(subset=["soc"]).reset_index(drop=True)
    return d, before - len(d)


def load_all(data_dir=DATA_DIR):
    """Return {trip name: cleaned table} for every trip file."""
    paths = sorted(Path(data_dir).rglob("Trip*.csv"))
    if not paths:
        raise FileNotFoundError(f"No Trip*.csv files found under {data_dir}")
    return {path.stem: clean_trip(path)[0] for path in paths}
