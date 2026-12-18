"""Combine the 168 NYC smoke hours into one table: AQA2020 inputs, references and published corrections.

Events (NYC local time): F1 = June 6-9, 2023 (96 h), F2 = June 28-30, 2023 (72 h).

Inputs (02_Prepared_Datasets/NYC_Wildfire_Hours/Per_Correction/, written by 2_Published_Corrections):
    Holder_Smoke/          raw CF1 and ATM, ambient T and RH, Queens T640 (method 736), Holder smoke CF1 + T
    Barkjohn_Comparison/   Barkjohn et al. (2022) smoke correction
    Hojeily_Hybrid/        Hojeily et al. (2026) MLR/RF hybrid
    Method_236/            original (uncorrected) Queens T640 record, method 236
    Elizabeth_BAM/         Elizabeth Lab Thermo 5014i BAM, method 183

Output: 02_Prepared_Datasets/NYC_Wildfire_Hours/NYC_wildfire_hours.csv (168 rows), read by the RF/NN notebook.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HOURS = ROOT / "02_Prepared_Datasets/NYC_Wildfire_Hours"
PER = HOURS / "Per_Correction"
OUT = HOURS / "NYC_wildfire_hours.csv"
EVENTS = {"F1": 96, "F2": 72}


def read(folder, pattern, columns):
    """Both events from one per-correction folder, keyed by UTC hour."""
    frames = []
    for event in EVENTS:
        (path,) = sorted((PER / folder).glob(f"{event}_*{pattern}"))
        frame = pd.read_csv(path, float_precision="round_trip")
        frames.append(frame.assign(event=event))
    frame = pd.concat(frames, ignore_index=True)
    # Files differ in ISO style ("T" or space), so join on the parsed UTC hour.
    frame["hour"] = pd.to_datetime(frame["Datetime UTC"], utc=True)
    return frame[["event", "hour", "Datetime UTC", "Datetime NYC", *columns]]


def main():
    base = read("Holder_Smoke", "atmospheric_corrected_vs_EPA.csv",
                ["PM25 raw standard CF1", "PM25 raw atmospheric", "Temperature ambient C",
                 "Relative humidity ambient percent", "EPA reference PM25", "PM25 Holder CF1 + T"])
    parts = [
        read("Barkjohn_Comparison", "Barkjohn_and_Holder_vs_EPA.csv", ["PM25 Barkjohn 2022"]),
        read("Hojeily_Hybrid", "PM25_calibrated_vs_EPA.csv", ["pm25_Hybrid"]),
        read("Method_236", "method_236_vs_EPA.csv", ["EPA reference PM25"]).rename(
            columns={"EPA reference PM25": "Queens College original (236)"}),
        read("Elizabeth_BAM", "AQA2020_joined_BAM.csv", ["Sample Measurement"]),
    ]
    table = base
    for part in parts:
        table = table.merge(part.drop(columns=["Datetime UTC", "Datetime NYC"]), on=["event", "hour"],
                            validate="one_to_one")
    table = table.rename(columns={
        "PM25 raw standard CF1": "Raw CF1", "PM25 raw atmospheric": "Raw ATM",
        "Temperature ambient C": "Ambient T (C)", "Relative humidity ambient percent": "Ambient RH (%)",
        "EPA reference PM25": "Queens College (736)", "Sample Measurement": "Elizabeth BAM (183)",
        "PM25 Holder CF1 + T": "Holder smoke CF1 + T", "PM25 Barkjohn 2022": "Barkjohn 2022",
        "pm25_Hybrid": "Hojeily hybrid"})
    table = table.sort_values("hour", kind="stable").reset_index(drop=True)
    table = table[["event", "Datetime UTC", "Datetime NYC", "Raw CF1", "Raw ATM", "Ambient T (C)", "Ambient RH (%)",
                   "Queens College (736)", "Queens College original (236)", "Elizabeth BAM (183)",
                   "Hojeily hybrid", "Holder smoke CF1 + T", "Barkjohn 2022"]]
    assert table["event"].value_counts().to_dict() == EVENTS
    assert np.isfinite(table.iloc[:, 3:].to_numpy(float)).all()
    table.to_csv(OUT, index=False, float_format="%.17g")
    print(f"{len(table)} hours -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
