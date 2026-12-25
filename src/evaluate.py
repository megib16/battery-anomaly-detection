"""Count which faults were caught and how many false alarms were raised."""

import pandas as pd

ROWS_PER_HOUR = 36000  # 10 rows per second


def evaluate(test, flags):
    """test: {name: table with a 'fault' column}; flags: {name: True/False per row}."""
    events, false_alarms, normal_rows = [], 0, 0
    for name, d in test.items():
        flag = flags[name]
        # each unbroken run of the same label is one event
        event_id = (d["fault"] != d["fault"].shift()).cumsum()
        for _, rows in d.groupby(event_id):
            label = rows["fault"].iloc[0]
            if label != "none":
                events.append((label, flag[rows.index].any(), flag[rows.index].mean()))
        # ignore the 1 s after a fault, where the signal jumps back to normal
        near_fault = (d["fault"] != "none").astype(int).rolling(11, min_periods=1).max() == 1
        alarm = flag & ~near_fault
        false_alarms += (alarm & ~alarm.shift(fill_value=False)).sum()  # count alarm starts
        normal_rows += (~near_fault).sum()

    events = pd.DataFrame(events, columns=["fault", "caught", "rows_flagged"])
    result = {}
    for label, g in events.groupby("fault"):
        result[f"{label}: events caught"] = f"{g['caught'].sum()}/{len(g)}"
        result[f"{label}: rows flagged %"] = float(round(100 * g["rows_flagged"].mean(), 1))
    result["false alarms per hour"] = float(round(false_alarms / (normal_rows / ROWS_PER_HOUR), 1))
    return result
