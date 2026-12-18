"""Build the three Barkjohn training sets from EPA's released PurpleAir smoke dataset.

Source (download link in README.md):
    01_Source_Data/Barkjohn_Original_Files/.../Finaldataset_correcteddatasetwholding_10_26_22.csv
    1,513,776 rows: every site-hour appears 12 times (corrections A-F x withholding LOBD/LOSO)
    with identical raw CF1 (PA), RH and reference (ref) values.

Outputs (02_Prepared_Datasets/):
    Barkjohn_3_Sites/    Barkjohn_3_sites_hourly.csv          1,569 h  Atascadero, Pinehurst, Missoula smoke
                         Barkjohn_3_sites_fold_assignments.csv
    Barkjohn_15_Sites/   Barkjohn_15_sites_hourly.csv         18,082 h  all Table 2 smoke-study periods
                         Barkjohn_15_sites_fold_assignments.csv
                         Barkjohn_15_sites_summary.csv
    Barkjohn_Full_Release/ Barkjohn_full_release_hourly.csv  126,148 h  every released site-hour, with cohort flags

Each site-hour is kept once (no averaging). Folds: each site's days are cut into five
consecutive date blocks (np.array_split), used by the validation in 3_RF_NN_Models.

Usage:  python build_barkjohn_datasets.py [output_root]   (default: 02_Prepared_Datasets)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = next((ROOT / "01_Source_Data/Barkjohn_Original_Files").rglob("Finaldataset_correcteddatasetwholding_10_26_22.csv"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "02_Prepared_Datasets"
CORE = ["PA", "RH", "ref", "monitortype"]
KEYS = ["city", "id", "hr"]

# Three-site sample: dates as stored in the source (timezone undocumented).
ATASCADERO_GROUPS = {
    "Atascadero_2020-08-17_to_2020-08-22_daily_PM25_exceedance_dates": [f"2020-08-{d}" for d in range(17, 23)],
    "Atascadero_2020-09-14_daily_PM25_exceedance_date": ["2020-09-14"],
    "Atascadero_2020-10-01_to_2020-10-04_daily_PM25_exceedance_dates": [f"2020-10-0{d}" for d in range(1, 5)],
}
THREE_SITE_PERIODS = {
    "Pinehurst_S": ("2018-10-20", "2018-10-27", "Pinehurst_2018-10-20_to_2018-10-27_prescribed_and_aged_wildfire_smoke"),
    "Missoula_S": ("2019-07-18", "2019-09-12", "Missoula_2019-07-18_to_2019-09-12_prescribed_smoke_study_period"),
}

# Barkjohn et al. (2022) Table 2: city label, location, reference, fire, study start/end, published N, placement.
TABLE2 = [
    ("Bend_S", "Bend, OR", "M903 Nephelometry", "Beachie Creek wildfire", "2020-08-01", "2020-10-19", 1758, "nearby"),
    ("Boise_S", "Boise, ID", "BAM-1020", "Aged OR smoke", "2020-08-01", "2020-10-20", 1753, "nearby"),
    ("El Portal_S", "El Portal, CA", "E-BAM", "Creek Fire", "2020-08-20", "2020-10-19", 1279, "nearby"),
    ("Forks of S._S", "Forks of Salmon, CA", "E-BAM", "Red Salmon Complex wildfire", "2020-08-14", "2020-10-20", 1199, "nearby"),
    ("Hoopa_S", "Hoopa, CA", "E-BAM", "Red Salmon Complex wildfire", "2020-07-31", "2020-10-20", 1632, "nearby"),
    ("Keeler_S", "Keeler, CA", "TEOM", "Creek wildfire", "2020-08-01", "2020-10-20", 1876, "nearby"),
    ("Oakridge_S", "Oakridge, OR", "BAM-1022", "Archie Creek wildfire", "2020-08-01", "2020-10-19", 1865, "nearby"),
    ("Oroville_S", "Oroville, CA", "E-BAM", "North Complex wildfire", "2020-08-26", "2020-10-15", 1016, "nearby"),
    ("Tulelake_S", "Tulelake, CA", "E-BAM", "Red Salmon Complex and Slater wildfires", "2020-07-31", "2020-10-20", 1720, "nearby"),
    ("Atascadero", "Atascadero, CA", "BAM-1020", "River-Dolan wildfire and ambient", "2020-08-01", "2020-10-19", 1850, "see Table 2 text"),
    ("Happy Camp_S", "Happy Camp, CA", "E-BAM", "Natchez wildfire", "2018-08-11", "2018-08-29", 348, "collocated"),
    ("Missoula_S", "Missoula, MT", "BAM-1020", "Prescribed", "2019-07-18", "2019-09-12", 1152, "collocated"),
    ("Oakley_S", "Oakley, UT", "E-Sampler", "Prescribed", "2019-11-01", "2019-11-04", 48, "collocated"),
    ("Pinehurst_S", "Pinehurst, CA", "BAM-1020", "Prescribed fire and aged wildfire smoke", "2018-10-20", "2018-10-27", 157, "collocated"),
    ("RTP_S", "RTP, NC", "Grimm", "Prescribed", "2019-03-13", "2019-03-31", 429, "collocated"),
]


def date_block_folds(city, day, n_folds=5):
    """Fold 1..n for each row: each city's recorded days cut into n consecutive blocks."""
    folds = np.zeros(len(city), dtype=int)
    day = pd.to_datetime(pd.Series(day).reset_index(drop=True))
    city = pd.Series(city).reset_index(drop=True)
    for site in city.unique():
        at_site = city.eq(site)
        for fold, block in enumerate(np.array_split(np.sort(day[at_site].unique()), n_folds), start=1):
            folds[(at_site & day.isin(block)).to_numpy()] = fold
    assert np.isin(folds, np.arange(1, n_folds + 1)).all()
    return folds


def load_unique_hours():
    """One row per (city, id, hr), after checking the 12 copies agree exactly."""
    raw = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    assert len(raw) == 1_513_776
    copies = raw.groupby(KEYS)
    assert copies.size().eq(12).all()
    assert copies[CORE].nunique(dropna=False).eq(1).all().all()
    unique = raw.drop_duplicates(KEYS, keep="first").copy()
    unique["day"] = unique.hr.str[:10]
    return unique


def three_sites(unique):
    parts = []
    for group, days in ATASCADERO_GROUPS.items():
        parts.append(unique[unique.city.eq("Atascadero") & unique.day.isin(days)].assign(selection_group=group))
    for city, (first, last, group) in THREE_SITE_PERIODS.items():
        parts.append(unique[unique.city.eq(city) & unique.day.between(first, last)].assign(selection_group=group))
    data = pd.concat(parts).sort_values(["city", "hr"], kind="stable")
    out = data[["hr", "city", "id", "PA", "RH", "ref"]].copy()
    out["monitortype"] = "not_specified"
    out["date_as_recorded"] = data.day
    out["selection_group"] = data.selection_group
    out["reference_instrument_from_paper"] = "Met One BAM-1020"
    assert len(out) == 1569 and out.city.value_counts().to_dict() == {"Missoula_S": 1152, "Atascadero": 260, "Pinehurst_S": 157}
    folds = out[["hr", "city"]].assign(day_as_recorded=out.date_as_recorded,
                                       CV_fold=date_block_folds(out.city, out.date_as_recorded))
    return out, folds


def fifteen_sites(unique):
    parts, summary = [], []
    for city, location, instrument, fire, first, last, n, placement in TABLE2:
        rows = unique[unique.city.eq(city) & unique.day.between(first, last)].sort_values("hr", kind="stable")
        assert len(rows) == n and rows.id.nunique() == 1, (city, len(rows), n)
        part = rows[["hr", "city", "id", "PA", "RH", "ref", "monitortype"]].assign(
            source_original_row_index=rows["Unnamed: 0"], location=location, fire_or_smoke_description=fire,
            reference_instrument_from_Table2=instrument, placement_from_Table2=placement,
            study_start_date=first, study_end_date=last, date_as_recorded=rows.day)
        parts.append(part)
        values = part[["PA", "RH", "ref"]].astype(float)
        summary.append(dict(city=city, location=location, reference_instrument=instrument, fire=fire,
                            placement=placement, start_date=first, end_date=last, published_N=n,
                            extracted_N=len(part), first_timestamp=part.hr.iloc[0], last_timestamp=part.hr.iloc[-1],
                            sensor_id=part.id.iloc[0], PA_min=values.PA.min(), PA_max=values.PA.max(),
                            reference_min=values.ref.min(), reference_max=values.ref.max(),
                            RH_min=values.RH.min(), RH_max=values.RH.max()))
    data = pd.concat(parts, ignore_index=True)
    assert len(data) == 18082 and data.city.nunique() == 15
    folds = pd.DataFrame(dict(source_row_0_based=np.arange(len(data)), city=data.city, hr=data.hr,
                              day_as_recorded=data.date_as_recorded,
                              CV_fold=date_block_folds(data.city, data.date_as_recorded)))
    return data, folds, pd.DataFrame(summary)


def full_release(unique, three, fifteen):
    data = unique.sort_values(["city", "hr"], kind="stable")
    out = pd.DataFrame({"city": data.city, "id": data.id, "hr": data.hr,
                        "CF1": data.PA.astype(float), "RH": data.RH.astype(float),
                        "EPA reference": data.ref.astype(float)})
    assert np.isfinite(out[["CF1", "RH", "EPA reference"]].to_numpy()).all()
    out["CV_fold"] = date_block_folds(out.city, out.hr.str[:10])
    key = out.city + "|" + out.hr
    out["in_previous_3_site_sample"] = key.isin(three.city + "|" + three.hr)
    out["in_Table_2_smoke_study"] = key.isin(fifteen.city + "|" + fifteen.hr)
    assert len(out) == 126_148 and out.city.nunique() == 27
    assert out.in_previous_3_site_sample.sum() == 1569 and out.in_Table_2_smoke_study.sum() == 18082
    return out


def main():
    unique = load_unique_hours()
    three, three_folds = three_sites(unique)
    fifteen, fifteen_folds, summary = fifteen_sites(unique)
    full = full_release(unique, three, fifteen)
    files = {
        "Barkjohn_3_Sites/Barkjohn_3_sites_hourly.csv": three,
        "Barkjohn_3_Sites/Barkjohn_3_sites_fold_assignments.csv": three_folds,
        "Barkjohn_15_Sites/Barkjohn_15_sites_hourly.csv": fifteen,
        "Barkjohn_15_Sites/Barkjohn_15_sites_fold_assignments.csv": fifteen_folds,
        "Barkjohn_15_Sites/Barkjohn_15_sites_summary.csv": summary,
        "Barkjohn_Full_Release/Barkjohn_full_release_hourly.csv": full,
    }
    for name, frame in files.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, float_format="%.17g" if "full_release" in name else None)
        print(f"{len(frame):>8,} rows  {path}")


if __name__ == "__main__":
    main()
