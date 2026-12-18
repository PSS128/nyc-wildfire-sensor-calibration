"""Compare observed PM2.5 references at a common daily grain; no calibration.

FRM has dates only: its AQS-local-standard 24-hour alignment is an explicit
assumption, not a verified sample start/stop time. Sparse FRM is never filled.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "04_Code/Environments/reference_plot_deps"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

DATA = ROOT / "02_Prepared_Datasets/Teledyne_BAM_FRM"
OUT = ROOT / "03_Results/Wildfire_2023/Reference_Instruments_FRM"
TELEDYNE = ROOT / "02_Prepared_Datasets/Queens_College/PM25_Recommended_736_636/PM25_88101_Queens_2023-05-02_to_2024-08-31.csv"
BAM = ROOT / "02_Prepared_Datasets/Elizabeth_Lab_BAM_183/Study_Period/PM25_Elizabeth_Lab_method183_observed_readings_2023-05-02_to_2024-08-31_UTC.csv"
FRM = ROOT / "01_Source_Data/Hojeily_Original_Files/queens_college_frm_data_only.txt"
MONITORS = ROOT / "02_Prepared_Datasets/Queens_College/Metadata/station_monitor_descriptions.csv"
MIN_HOURS = 18
EST = timezone(timedelta(hours=-5))
FIRST, LAST = "2023-05-02", "2024-08-31"
EVENTS = [("F1", "2023-06-06", "2023-06-10"), ("F2", "2023-06-28", "2023-07-01")]
VALUE_COLS = ["Teledyne_Queens_daily_ug_m3", "BAM_Elizabeth_daily_ug_m3", "FRM_Queens_reported_ug_m3"]


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_text(series):
    return ";".join(sorted({str(x) for x in series.dropna() if str(x) not in ["", "nan"]}))


def hourly_daily(path, prefix, station, valid_pairs):
    d = pd.read_csv(path, dtype={"State Code":str, "County Code":str, "Site Num":str, "POC":str, "Method Code":str})
    d["utc"] = pd.to_datetime(d["Date GMT"]+" "+d["Time GMT"], utc=True)
    d["local"] = pd.to_datetime(d["Date Local"]+" "+d["Time Local"])
    assert d.utc.is_unique and d["Sample Measurement"].notna().all()
    assert set(zip(d.POC, d["Method Code"])) == valid_pairs
    assert ((d["State Code"]+"-"+d["County Code"].str.zfill(3)+"-"+d["Site Num"].str.zfill(4)) == station).all()
    assert d["Parameter Code"].eq(88101).all()
    assert set(d["Units of Measure"]) == {"Micrograms/cubic meter (LC)"}
    assert ((d.utc.dt.tz_localize(None)-d.local).dt.total_seconds() == 5*3600).all()
    d["date"] = d.local.dt.normalize()
    g = d.groupby("date")["Sample Measurement"].agg(["count", "mean"])
    g.columns = [prefix+"_hours", prefix+"_mean_available_hours_ug_m3"]
    g[prefix+"_daily_ug_m3"] = g[prefix+"_mean_available_hours_ug_m3"].where(g[prefix+"_hours"] >= MIN_HOURS)
    g[prefix+"_methods"] = d.groupby("date")["Method Code"].agg(unique_text)
    g[prefix+"_POCs"] = d.groupby("date")["POC"].agg(unique_text)
    g[prefix+"_qualifiers"] = d.groupby("date")["Qualifier"].agg(unique_text)
    return g, dict(file=path.relative_to(ROOT).as_posix(), rows=len(d), station=station,
                   latitude=float(d.Latitude.iloc[0]), longitude=float(d.Longitude.iloc[0]),
                   observed_streams=sorted([list(x) for x in valid_pairs]),
                   first_utc=str(d.utc.min()), last_utc=str(d.utc.max()))


def build_daily():
    a, a_meta = hourly_daily(TELEDYNE, "Teledyne_Queens", "36-081-0124", {("24","736"),("4","636")})
    b, b_meta = hourly_daily(BAM, "BAM_Elizabeth", "34-039-0004", {("3","183")})
    frm = pd.read_csv(FRM, dtype={"SiteCode":str, "POC":str, "AuxID":str})
    assert set(frm.SiteCode) == {"360810124"} and set(frm.POC) == {"1"}
    assert set(frm.Dataset) == {"EPAPM25MFRMD"}
    frm["date"] = pd.to_datetime(frm.Date, format="%m/%d/%Y")
    assert frm.date.is_unique and frm.MF_Val.notna().all()
    days = pd.date_range(FIRST, LAST, freq="D", name="Date_AQS_LST")
    daily = pd.DataFrame(index=days).join(a).join(b)
    values = frm.set_index("date")
    daily["FRM_Queens_reported_ug_m3"] = values.MF_Val.reindex(days)
    daily["FRM_source_date"] = values.Date.reindex(days)
    daily["FRM_POC"] = values.POC.reindex(days)
    daily["FRM_AuxID"] = values.AuxID.reindex(days)
    daily["FRM_value_supplied"] = daily.FRM_Queens_reported_ug_m3.notna()
    for prefix in ["Teledyne_Queens", "BAM_Elizabeth"]:
        daily[prefix+"_hours"] = daily[prefix+"_hours"].fillna(0).astype(int)
        daily[prefix+"_coverage_fraction"] = daily[prefix+"_hours"] / 24
        daily[prefix+"_status"] = np.select([daily[prefix+"_hours"].eq(0), daily[prefix+"_hours"].lt(MIN_HOURS)],
                                          ["No supplied hourly readings", "Fewer than 18 hourly readings"], default="Daily mean has at least 18 hours")
    start = days.tz_localize(EST).tz_convert("UTC")
    end = start+pd.Timedelta(days=1)
    daily["Period_start_UTC"] = start.astype(str)
    daily["Period_end_UTC_exclusive"] = end.astype(str)
    daily["Period_start_NYC"] = start.tz_convert("America/New_York").astype(str)
    daily["Period_end_NYC_exclusive"] = end.tz_convert("America/New_York").astype(str)
    for event, first, last in EVENTS:
        e1 = pd.Timestamp(first, tz="America/New_York").tz_convert("UTC")
        e2 = pd.Timestamp(last, tz="America/New_York").tz_convert("UTC")
        daily[event+"_NYC_overlap_hours"] = [max(0., (min(t2,e2)-max(t1,e1)).total_seconds()/3600) for t1,t2 in zip(start,end)]
    daily["All_three_values_available"] = daily[VALUE_COLS].notna().all(axis=1)
    daily["Both_continuous_monitors_have_24_hours"] = daily.Teledyne_Queens_hours.eq(24) & daily.BAM_Elizabeth_hours.eq(24)
    daily["FRM_timing_basis"] = np.where(daily.FRM_value_supplied, "AQS local-standard 24h day assumed; exact source sample times unavailable", "No supplied FRM reading")
    daily["Teledyne_minus_FRM_ug_m3"] = daily.Teledyne_Queens_daily_ug_m3-daily.FRM_Queens_reported_ug_m3
    daily["BAM_minus_FRM_ug_m3"] = daily.BAM_Elizabeth_daily_ug_m3-daily.FRM_Queens_reported_ug_m3
    daily["Teledyne_minus_BAM_ug_m3"] = daily.Teledyne_Queens_daily_ug_m3-daily.BAM_Elizabeth_daily_ug_m3
    daily["PM25_units"] = "ug/m3"
    daily["Teledyne_site"] = "36-081-0124"
    daily["BAM_site"] = "34-039-0004"
    daily["FRM_site"] = "36-081-0124"
    daily = daily.reset_index()
    first_cols = ["Date_AQS_LST", *VALUE_COLS, "Teledyne_Queens_hours", "BAM_Elizabeth_hours", "FRM_value_supplied", "All_three_values_available"]
    daily = daily[first_cols+[c for c in daily if c not in first_cols]]
    june = daily.loc[daily.Date_AQS_LST.between("2023-06-01","2023-06-30")].copy()
    matched = june.loc[june.All_three_values_available].copy()
    wildfire = matched.loc[(matched.F1_NYC_overlap_hours>0) | (matched.F2_NYC_overlap_hours>0)].copy()
    assert len(june) == 30 and june.Teledyne_Queens_hours.sum() == 720
    assert june.FRM_value_supplied.sum() == 10
    assert wildfire.Date_AQS_LST.dt.strftime("%Y-%m-%d").tolist() == ["2023-06-06","2023-06-29"]
    return daily, june, matched, wildfire, frm, [a_meta, b_meta]


def draw_graph(june):
    plt.rcParams.update({"font.family":"DejaVu Sans", "svg.fonttype":"none", "figure.facecolor":"white", "savefig.facecolor":"white"})
    fig = plt.figure(figsize=(12.6,8.1))
    ax = fig.add_axes([.095,.29,.87,.535])
    x = june.Date_AQS_LST+pd.Timedelta(hours=12)
    ax.plot(x,june.Teledyne_Queens_daily_ug_m3, color="#3466a0", marker="o", markersize=4, lw=1.8, label="Teledyne T640 - Queens")
    ax.plot(x,june.BAM_Elizabeth_daily_ug_m3, color="#c06b31", marker="s", markersize=3.5, lw=1.8, linestyle="--", label="BAM - Elizabeth, NJ")
    mask = june.FRM_value_supplied
    points = ax.scatter(x[mask],june.loc[mask,"FRM_Queens_reported_ug_m3"], color="#28644c", marker="D", s=58, edgecolor="white", linewidth=.65, zorder=5, label="Gravimetric FRM - Queens")
    assert len(points.get_offsets()) == 10
    maxval = float(june[VALUE_COLS].max().max())
    minval = float(june[VALUE_COLS].min().min())
    lo = min(0,math.floor(minval/10)*10); hi=math.ceil(maxval*1.17/50)*50
    ax.set_ylim(lo,hi); ax.set_xlim(pd.Timestamp("2023-06-01"),pd.Timestamp("2023-07-01"))
    for (event,first,last),color in zip(EVENTS,["#e7e4db","#f4e5c6"]):
        e1=pd.Timestamp(first,tz="America/New_York").tz_convert(EST).tz_localize(None)
        e2=pd.Timestamp(last,tz="America/New_York").tz_convert(EST).tz_localize(None)
        ax.axvspan(e1,e2,color=color,alpha=.6,zorder=0)
        ax.text(e1+(e2-e1)/2,hi*.955,event,ha="center",fontsize=11,weight="bold",color="#5b554b")
    for day,offset in [("2023-06-06",(10,-20)),("2023-06-29",(-82,17))]:
        row=june.loc[june.Date_AQS_LST.eq(day)].iloc[0]
        ax.annotate(f"FRM {row.FRM_Queens_reported_ug_m3:.2f}", xy=(row.Date_AQS_LST+pd.Timedelta(hours=12),row.FRM_Queens_reported_ug_m3),
                    xytext=offset,textcoords="offset points",fontsize=9.5,color="#20513e",
                    bbox=dict(boxstyle="round,pad=.25",facecolor="white",edgecolor="none",alpha=.85))
    ax.set_xticks(pd.to_datetime(["2023-06-01","2023-06-06","2023-06-11","2023-06-16","2023-06-21","2023-06-26","2023-06-30"]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set_ylabel("PM₂.₅ (µg/m³)",fontsize=12)
    ax.set_xlabel("EPA local-standard sample date (June 2023)",fontsize=11,labelpad=10)
    ax.grid(axis="y",alpha=.19); ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=10.5)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.888),ncol=3,frameon=False,fontsize=10)
    fig.suptitle("Teledyne, BAM and gravimetric FRM reference measurements",fontsize=17,y=.977)
    fig.text(.53,.929,"June 2023 daily comparison with F1 and F2 highlighted",ha="center",fontsize=12,color="#454545")
    notes=[
        "Teledyne and BAM: daily means with at least 18 of 24 hourly readings. Gaps stay blank.",
        "FRM: supplied filter values on reported dates, shown as unconnected points. Wildfire-window samples: June 6 and June 29 only.",
        "Daily periods use AQS local standard time (UTC-5). FRM start/stop times are unavailable; matching its dates to this basis is assumed.",
        "F1: June 6-9; F2: June 28-30, NYC dates. Shading uses the actual NYC windows, converted to the plot's time basis.",
        "Teledyne and FRM are at Queens College. BAM is at Elizabeth Lab, NJ; differences include spatial variation.",
    ]
    for y,line in zip([.185,.153,.121,.089,.057],notes): fig.text(.095,y,line,fontsize=8.8,color="#3d3d3d")
    png=OUT/"Teledyne_BAM_FRM_June_2023.png"
    fig.savefig(png,dpi=300)
    fig.savefig(OUT/"Teledyne_BAM_FRM_June_2023.svg")
    plt.close(fig)
    pdf=canvas.Canvas(str(OUT/"Teledyne_BAM_FRM_June_2023.pdf"),pagesize=(12.6*72,8.1*72))
    pdf.setTitle("June 2023 PM2.5 reference comparison: Teledyne, BAM and FRM")
    pdf.drawImage(ImageReader(str(png)),0,0,width=12.6*72,height=8.1*72)
    pdf.showPage(); pdf.save()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for p in [DATA,OUT]:p.mkdir(parents=True,exist_ok=True)
    sources={p:digest(p) for p in [TELEDYNE,BAM,FRM,MONITORS]}
    daily,june,matched,wildfire,frm,streams=build_daily()
    frames={"PM25_Teledyne_BAM_FRM_daily_2023-05-02_to_2024-08-31.csv":daily,
            "PM25_Teledyne_BAM_FRM_June_2023_daily.csv":june,
            "PM25_Teledyne_BAM_FRM_June_2023_matched_FRM_days.csv":matched,
            "PM25_Teledyne_BAM_FRM_wildfire_matched_days.csv":wildfire}
    for name,frame in frames.items():
        path=DATA/name; frame.to_csv(path,index=False,encoding="utf-8-sig")
        back=pd.read_csv(path)
        assert len(back)==len(frame)
        np.testing.assert_allclose(back[VALUE_COLS],frame[VALUE_COLS],rtol=1e-13,atol=1e-12,equal_nan=True)
    draw_graph(june)
    write_notes_and_manifest(daily,june,matched,wildfire,frm,streams,sources)


def write_notes_and_manifest(daily,june,matched,wildfire,frm,streams,sources):
    counts=dict(full_study_daily_rows=len(daily), June_daily_rows=len(june),
        June_Teledyne_daily_values=int(june.Teledyne_Queens_daily_ug_m3.notna().sum()),
        June_BAM_daily_values=int(june.BAM_Elizabeth_daily_ug_m3.notna().sum()),
        June_FRM_values=int(june.FRM_value_supplied.sum()), June_all_three_matched_days=len(matched),
        wildfire_all_three_matched_days=len(wildfire), supplied_FRM_total_rows=len(frm),
        supplied_FRM_rows_in_study=int(daily.FRM_value_supplied.sum()))
    method="""TELEDYNE, BAM AND GRAVIMETRIC FRM: DAILY REFERENCE COMPARISON

The graph shows June 2023 and shades the NYC F1 (June 6-9) and F2 (June 28-30)
wildfire windows. Three measured reference series are shown on one time axis.
No PurpleAir readings, calibration predictions or fitted models are included.

INSTRUMENTS AND LOCATIONS
Teledyne: Queens College, 36-081-0124. June uses corrected T640, POC24/method736.
The full study dataset follows the existing EPA-preferred sequential series:
POC24/method736, then POC4/method636 after July 14, 2023. UTC hours are unique;
different POCs are not averaged together at one hour. Days containing a stream
transition retain both method and POC identifiers in the daily metadata.
BAM: Elizabeth Lab, NJ, 34-039-0004, POC3/method183, Thermo 5014i-family beta
attenuation. This station differs geographically from Queens, so differences
include spatial variation and cannot isolate instrument bias.
FRM: supplied queens_college_frm_data_only.txt, dataset EPAPM25MFRMD, Queens
360810124/POC1. Original MF_Val values are retained. AuxID=7 is an identifier,
not an inferred method code. The supplied file has no explicit unit, method,
sample-duration or start/stop fields. Values are interpreted as PM2.5 ug/m3
from the user's FRM dataset description. Current AQS monitor metadata identifies
POC1's last method as 145, R&P Model2025 sequential gravimetric sampling; that
current description does not verify the method used for each historical sample.

TIME AND AVERAGING
1. Check each hourly file for unique UTC timestamps and the requested station,
parameter, POC/method and units. Verify that source Date Local/Time Local equals
UTC minus five hours throughout both hourly files.
2. Compute unweighted means of observed hourly values by the source AQS Date
Local. These are fixed local-standard (UTC-5) days, not civil NYC daylight-time
days. EPA documents local-standard midnight-to-midnight daily summaries:
https://aqs.epa.gov/aqsweb/airdata/FileFormats.html
3. Require at least 18 of 24 hourly observations to publish an analysis daily
mean. This is this comparison's coverage rule, not a claim that the result is
an official EPA daily regulatory summary. Store both hourly counts and the mean
of all available hours, including lower-coverage days, in separate columns.
The approved daily field and graph remain blank where fewer than 18 hours exist.
4. Join each supplied FRM value to its reported date, assuming that it represents
the same AQS local-standard 24-hour day. The file does not provide the sampler's
actual start/stop times, so this alignment is provisional rather than independently
verified. Explicit UTC and NYC daily interval columns make the assumption visible.
5. Do not repeat an FRM result across 24 hourly rows, fill missing samples or draw
a line interpolating FRM over unobserved days. Plot only actual supplied FRM points.
6. Shade the original NYC wildfire windows after converting their exact endpoints
to the plot's local-standard basis. Each daily row also records exact hours of
overlap with each NYC window. In June a local-standard day runs 01:00-01:00 NYC.
7. Preserve source negative values and informational wildfire qualifiers. Do not
clip, interpolate, calibrate or remove flagged wildfire observations.

WHAT IS AVAILABLE
The source FRM file has June wildfire-window readings on June 6 (58.66 ug/m3)
and June 29 (26.83 ug/m3). It has no supplied reading on June 7-9, June 28 or
June 30. The June 7 optical-monitor peak therefore has no concurrent supplied
FRM sample. Eight June dates have all three usable daily values; only two are
inside the requested wildfire windows. No small-sample accuracy ranking or R2
claim is made. Reported difference columns are arithmetic comparisons, not proof
of calibration error, given the FRM timing assumption and the BAM's location.

The complete daily calendar covers May 2, 2023-August 31, 2024 (the study period).
FRM samples after August 2024 remain intact in the original source but are outside
this comparison. BAM method183 ends July 1, 2024 04:00 UTC; method209 is not silently
substituted. Missing daily BAM values remain blank after the method183 series ends.

SOURCE DOCUMENTATION
EPA hourly archive: https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2023.zip
EPA format and time conventions: https://aqs.epa.gov/aqsweb/airdata/FileFormats.html
Source files, hashes, exact observed streams and output counts are recorded in
provenance_and_validation.json. The original FRM text and hourly CSVs are unchanged.
"""
    (DATA/"README.txt").write_text(method+"\nCOUNTS\n"+json.dumps(counts,indent=2)+"\n",encoding="utf-8")
    (OUT/"README.txt").write_text("JUNE 2023: THREE REFERENCE SERIES ON ONE GRAPH\n\n"
        "Teledyne_BAM_FRM_June_2023.pdf: one-page graph for sharing.\n"
        "Teledyne_BAM_FRM_June_2023.png: same graph at 300 dpi.\n"
        "Teledyne_BAM_FRM_June_2023.svg: vector version.\n\n"
        "Data and full method: 02_Prepared_Datasets/Teledyne_BAM_FRM/\n"
        "PM25_Teledyne_BAM_FRM_June_2023_daily.csv: 30 calendar days.\n"
        "PM25_Teledyne_BAM_FRM_June_2023_matched_FRM_days.csv: 8 dates with all three values.\n"
        "PM25_Teledyne_BAM_FRM_wildfire_matched_days.csv: 2 wildfire dates with all three values.\n"
        "PM25_Teledyne_BAM_FRM_daily_2023-05-02_to_2024-08-31.csv: full study calendar.\n\n"
        "Daily means require 18/24 hours; missing values remain blank. FRM dates are\n"
        "assumed to use the AQS local-standard day because exact sample times are\n"
        "not provided. Teledyne/FRM are at Queens; BAM is at Elizabeth, NJ.\n",encoding="utf-8")
    definitions={
        "Date_AQS_LST":("Calendar date of the midnight-to-midnight fixed UTC-5 day","date"),
        "Teledyne_Queens_daily_ug_m3":("Mean hourly T640 value if at least 18 hours are available; otherwise blank","ug/m3"),
        "BAM_Elizabeth_daily_ug_m3":("Mean hourly method183 value if at least 18 hours are available; otherwise blank","ug/m3"),
        "FRM_Queens_reported_ug_m3":("Original supplied MF_Val on its reported date; not recalculated; units interpreted from dataset description","ug/m3 assumed from dataset description"),
        "Teledyne_Queens_hours":("Number of distinct observed Teledyne hours in the day","hours"),
        "BAM_Elizabeth_hours":("Number of distinct observed BAM hours in the day","hours"),
        "FRM_value_supplied":("Whether the supplied FRM text includes this date; false does not establish whether it was scheduled","boolean"),
        "All_three_values_available":("Both continuous daily means meet coverage and a supplied FRM value is present; timing alignment remains assumed","boolean"),
        "FRM_timing_basis":("The FRM date convention and exact sample-time limitation","text"),
        "F1_NYC_overlap_hours":("Hours of the assumed daily interval overlapping June6-9 NYC event","hours"),
        "F2_NYC_overlap_hours":("Hours of the assumed daily interval overlapping June28-30 NYC event","hours"),
        "Period_start_UTC":("Beginning of daily interval, inclusive","UTC datetime"),
        "Period_end_UTC_exclusive":("End of daily interval, exclusive","UTC datetime"),
        "Period_start_NYC":("Same interval start in NYC civil time, including DST","NYC datetime"),
        "Period_end_NYC_exclusive":("Same interval end in NYC civil time, exclusive","NYC datetime"),
    }
    rows=[]
    for c in daily:
        if c in definitions: definition,unit=definitions[c]
        elif c.endswith("_mean_available_hours_ug_m3"):
            definition,unit="Mean of all observed hours, even when fewer than 18; not the plotted daily value if coverage is insufficient","ug/m3"
        elif c.endswith("_coverage_fraction"):
            definition,unit="Observed distinct hourly values divided by 24","fraction"
        elif c.endswith("_methods"):
            definition,unit="Unique AQS method codes contributing observed hours on this day; semicolon-separated at processing transitions","method identifier"
        elif c.endswith("_POCs"):
            definition,unit="Unique POCs contributing observed hours on this day; each UTC hour has only one selected measurement","POC identifier"
        elif c.endswith("_qualifiers"):
            definition,unit="Unique nonblank source qualifiers on the day, retained without excluding wildfire observations","qualifier identifier"
        elif c.endswith("_status"):
            definition,unit="Explains missing or coverage-qualified analysis daily means","text"
        elif "_minus_" in c:
            definition,unit="First named daily concentration minus second; blank if either value is unavailable; descriptive, not a calibration-error estimate","ug/m3"
        elif c.endswith("_site"):
            definition,unit="AQS state-county-site identifier for this instrument's station","station identifier"
        elif c=="FRM_source_date": definition,unit="Original MM/DD/YYYY date string supplied with the FRM value","date string"
        elif c=="FRM_POC": definition,unit="Original supplied FRM POC, without interpreting it as a method code","POC identifier"
        elif c=="FRM_AuxID": definition,unit="Original supplied auxiliary identifier; meaning not documented in source","source identifier"
        elif c=="Both_continuous_monitors_have_24_hours": definition,unit="Whether both hourly reference streams have all 24 observations on this date","boolean"
        elif c=="PM25_units": definition,unit="Concentration-unit label; FRM unit interpretation is documented in README","text"
        else: raise ValueError("Missing data definition for "+c)
        rows.append(dict(column=c,definition=definition,units=unit))
    pd.DataFrame(rows).to_csv(DATA/"Data_dictionary.csv",index=False,encoding="utf-8-sig")
    assert all(digest(p)==h for p,h in sources.items())
    artifacts=[p for directory in [DATA,OUT] for p in directory.iterdir() if p.is_file() and p.name!="provenance_and_validation.json"]
    metadata=dict(created_at=datetime.now(ZoneInfo("America/New_York")).isoformat(),
        script=dict(file=Path(__file__).resolve().relative_to(ROOT).as_posix(),sha256=digest(Path(__file__))),
        sources=[dict(file=p.relative_to(ROOT).as_posix(),sha256=h) for p,h in sources.items()],
        counts=counts, hourly_streams=streams, daily_minimum_hours=18,
        time_basis="AQS local-standard midnight-to-midnight (UTC-5), verified for hourly sources; assumed for FRM reported dates",
        FRM=dict(dataset="EPAPM25MFRMD",station="36-081-0124",POC="1",AuxID="7",exact_sample_times_available=False,
                 historical_method_code_in_source=False,unit_field_in_source=False,
                 units_assumption="PM2.5 ug/m3 based on user description; values unchanged",interpolation=False),
        comparison_scope="Descriptive daily comparison; BAM is a different location; FRM time alignment assumed; no calibration/error ranking",
        versions=dict(python=sys.version.split()[0],pandas=pd.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,
                      reportlab=getattr(sys.modules["reportlab"],"Version","not_reported")),
        graph_counts=dict(Teledyne_points=int(june.Teledyne_Queens_daily_ug_m3.notna().sum()),BAM_points=int(june.BAM_Elizabeth_daily_ug_m3.notna().sum()),FRM_points=int(june.FRM_value_supplied.sum())),
        checks=dict(hourly_UTC_unique=True,hourly_dates_verify_fixed_UTC_minus5=True,original_values_preserved=True,
                    missing_FRM_not_filled=True,no_hourly_FRM_replication=True,at_least18_hours_for_graphed_continuous_means=True,
                    daily_CSV_readback_verified=True,source_hashes_unchanged=True),
        outputs=[dict(file=p.relative_to(ROOT).as_posix(),sha256=digest(p),bytes=p.stat().st_size) for p in sorted(artifacts)])
    (DATA/"provenance_and_validation.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(dataset_folder=str(DATA),graph_folder=str(OUT),counts=counts,
        wildfire_matched_values=wildfire[["Date_AQS_LST",*VALUE_COLS]].assign(Date_AQS_LST=lambda d:d.Date_AQS_LST.dt.strftime("%Y-%m-%d")).to_dict("records")),indent=2),flush=True)


if __name__=="__main__":main()
