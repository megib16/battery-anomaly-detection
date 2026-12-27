# Battery anomaly detection

Detects unusual behaviour in the high-voltage battery data of an electric car, and compares a simple statistical method (z-score) with a machine learning one (Isolation Forest).

## Data

70 recorded trips, sampled 10 times per second, with pack-level voltage, current, temperature and state of charge (SoC). There are no cell voltages or insulation values.

Source: M. Steinstraeter, J. Buberger, D. Trifonov (Technical University of Munich), [Battery and Heating Data in Real Driving Cycles](https://ieee-dataport.org/open-access/battery-and-heating-data-real-driving-cycles), IEEE DataPort, doi: 10.21227/6jr9-5235. Recorded with a BMW i3 (60 Ah).

The data files are not part of this repository.

## Method

1. **Clean.** Rows without a real SoC value are dropped (missing values where logging stopped, and one zero). 1,063,999 of 1,094,793 rows remain.
2. **Split by whole trip.** 56 trips for training and 14 for testing. Neighbouring rows are nearly identical, so splitting by row would make the test too easy.
3. **Add fake faults to the test trips**, because the data has no labelled faults:

   | Fault | Per test trip | What it imitates |
   |---|---|---|
   | Spike | 5 single rows, voltage off by 10 to 20 V | Loose contact or electrical noise |
   | Stuck | Voltage frozen for 30 s | Sensor stops updating |
   | Drift | Temperature rises to 8 °C too high over 60 s | Sensor slowly going wrong |

4. **Build features.** The raw values, then also the voltage step since the last row, how flat the voltage was over 5 s, and the temperature change over 10 s. Only past rows are used.
5. **Detect.** Both methods learn from the training trips. Each threshold is set so that 0.5 % of training rows are flagged.

## Results

| On the 14 test trips | z-score, raw | z-score, with changes | Forest, raw | Forest, with changes |
|---|---|---|---|---|
| Spikes caught | 0 / 70 | 70 / 70 | 0 / 70 | 1 / 70 |
| Drifts caught | 0 / 14 | 14 / 14 | 2 / 14 | 6 / 14 |
| Stuck sensors caught | 0 / 14 | 0 / 14 | 1 / 14 | 1 / 14 |
| False alarms per hour | 6.7 | 48.0 | 14.4 | 25.1 |

A fault counts as caught if at least one of its rows is flagged. Alarms in the 1 s after a fault are not counted as false.

![Faults caught by each method](results/detection.png)

- The features mattered more than the method: with change features, the z-score catches every spike and drift.
- The z-score did better than Isolation Forest on these faults. A likely reason, not yet tested, is that each fault is extreme in only one feature.
- Neither method handles a stuck sensor well.

## Limitations

- The faults are invented. These results do not show that real battery faults would be caught.
- The change features were chosen knowing which faults had been added, so the results are optimistic.
- 48 false alarms per hour is too many for a real warning system.
- The two methods have the same threshold rule but different false alarm rates, so the columns are not a like-for-like comparison.

## Run it

Put the trip CSV files anywhere under `data/`, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run.py   # prints the table, writes results/
pytest              # runs the tests
```

## Code

| File | Contents |
|---|---|
| `src/data.py` | Loading and cleaning |
| `src/faults.py` | Train/test split and fake faults |
| `src/detectors.py` | Features, z-score, Isolation Forest |
| `src/evaluate.py` | Caught faults and false alarms |
| `src/run.py` | Runs the whole pipeline |
| `notebooks/01_notebook.ipynb` | Exploration |

## Next steps

- A longer window for detecting a stuck sensor.
- A feature for voltage that the current does not explain.
- Fewer false alarms, for example by requiring several flagged rows in a row where the fault type allows it.
- An autoencoder, evaluated the same way.
- Separate trips for choosing thresholds and for the final score.
