"""Validation report: temporal (date-block) and spatial (leave-one-site-out) validation of the 3-site RF and NN,
plus agreement between correction methods during the June 2023 NYC smoke events.

Reads results already produced by RF_NN_Barkjohn_Calibration.ipynb (nothing is retrained here):
  03_Results/RF_NN_Notebook_Outputs/baseline/            FOLD_SCHEME = "date_blocks"
  03_Results/RF_NN_Notebook_Outputs/leave_one_site_out/  FOLD_SCHEME = "regions"
and the NYC hours (02_Prepared_Datasets/NYC_Wildfire_Hours) with the baseline run's RF and NN predictions:
raw ATM plus the nine corrections in the paper (three published, six RF/NN).

Writes one PDF, a PNG per page and CSVs to
  03_Results/Validation_Reports/3_sites/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch, Rectangle
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "03_Results/RF_NN_Notebook_Outputs"
TRAIN_FILE = ROOT / "02_Prepared_Datasets/Barkjohn_3_Sites/Barkjohn_3_sites_hourly.csv"
NYC_FILE = ROOT / "02_Prepared_Datasets/NYC_Wildfire_Hours/NYC_wildfire_hours.csv"
NYC_MODELS = RUNS / "baseline/NYC_hourly_predictions.csv"   # the six RF/NN predictions reported in the paper
OUT = ROOT / "03_Results/Validation_Reports/3_sites"
OUT.mkdir(parents=True, exist_ok=True)

EMBARGO_DAYS = 1
SITES = ["Atascadero", "Missoula_S", "Pinehurst_S"]
SITE_LABEL = {"Atascadero": "Atascadero, CA (2020)", "Missoula_S": "Missoula, MT (2019)",
              "Pinehurst_S": "Pinehurst, CA (2018)"}
LOSO_NAME = {"Atascadero": "Atascadero, CA", "Missoula_S": "Missoula, MT", "Pinehurst_S": "Pinehurst, CA"}

# Colours (checked with the colour validator: RF/NN pair, the five fold colours, the two schemes).
RF_C, NN_C = "#7b2fb5", "#2f8f5b"
DATE_C, LOSO_C = "#257de0", "#f47230"
FOLD_C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
REF_C, BAM_C = "#191919", "#7a5230"
TEXT2, GRID = "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": "#333333"})

# The 11 accuracy metrics: column, panel title, which direction is better, ideal value (reference line).
METRICS = [("r2", "r²  (Pearson)", "higher is better (max 1)", 1),
           ("R2", "R²  (coef. of determination)", "closer to 1 is better", 1),
           ("MAE", "MAE (µg/m³)", "lower is better", None),
           ("RMSE", "RMSE (µg/m³)", "lower is better", None),
           ("MBE", "MBE (µg/m³)", "closer to 0 is better", 0),
           ("NMAE", "NMAE", "lower is better", None),
           ("NRMSE_percent", "NRMSE (%)", "lower is better", None),
           ("NMBE_percent", "NMBE (%)", "closer to 0 is better", 0),
           ("slope", "Slope", "closer to 1 is better", 1),
           ("intercept", "Intercept (µg/m³)", "closer to 0 is better", 0),
           ("negative_hours", "Neg. n (hours < 0)", "lower is better (0 best)", 0)]

pages = []   # (file stem, figure)


def save(stem, fig):
    pages.append((stem, fig))
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")


def footer(fig, text):
    fig.text(0.01, 0.005, text, fontsize=8, color=TEXT2, ha="left", va="bottom")


# ----------------------------------------------------------------------------------------------- data
train = pd.read_csv(TRAIN_FILE).rename(columns={"city": "site", "ref": "reference"})
train["time"] = pd.to_datetime(train["hr"])
train["day"] = train["time"].dt.normalize()

db_oof = pd.read_csv(RUNS / "baseline/validation_held_out_predictions_3_sites.csv")
lo_oof = pd.read_csv(RUNS / "leave_one_site_out/validation_held_out_predictions_3_sites.csv")
db_met = pd.read_csv(RUNS / "baseline/validation_metrics.csv")
lo_met = pd.read_csv(RUNS / "leave_one_site_out/validation_metrics.csv")
db_met, lo_met = db_met[db_met.training_set.eq("3_sites")], lo_met[lo_met.training_set.eq("3_sites")]
for frame in (db_oof, lo_oof):
    assert np.array_equal(frame["reference"].to_numpy(), train["reference"].to_numpy())
    frame["time"], frame["day"] = train["time"], train["day"]

# Combined metrics table.
combined = pd.concat([db_met.assign(validation="Date blocks (new days)"),
                      lo_met.assign(validation="Leave one site out (new places)")])
keep = ["validation", "model", "evaluation", "n", "n_train", "reference_mean", "predicted_mean"] + [m[0] for m in METRICS]


def split_masks(df, folds, fold):
    """Same rule as the notebook: test = the fold; drop +/- EMBARGO_DAYS around each site's test days."""
    test = folds.eq(fold)
    train_mask = ~test
    for site in df["site"].unique():
        at = df["site"].eq(site)
        days = df.loc[test & at, "day"].drop_duplicates()
        banned = set(days)
        for k in range(1, EMBARGO_DAYS + 1):
            banned |= set(days - pd.Timedelta(days=k)) | set(days + pd.Timedelta(days=k))
        train_mask &= ~(at & df["day"].isin(banned))
    return train_mask, test


# ------------------------------------------------------------------------------- page: equations (1/2)
def equations_page_accuracy():
    fig = plt.figure(figsize=(13, 8.6))
    fig.suptitle("Error metrics: equations and how to read them", x=0.03, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.03, 0.915, r"$p_i$ = model prediction,  $y_i$ = reference monitor,  $n$ = hours,  "
             r"$\bar{p},\ \bar{y}$ = means.  Error = prediction $-$ reference (positive = over-predicts).",
             fontsize=11, color="#333333")
    rows = [
        ("r²", r"$r^2=\dfrac{\left[\sum(p_i-\bar{p})(y_i-\bar{y})\right]^2}{\sum(p_i-\bar{p})^2\,\sum(y_i-\bar{y})^2}$",
         "How well the prediction follows the reference's ups and downs", "Closer to 1"),
        ("R²", r"$R^2=1-\dfrac{\sum(p_i-y_i)^2}{\sum(y_i-\bar{y})^2}$",
         "Share of the reference's variation explained (can go below 0)", "Closer to 1"),
        ("MAE", r"$\mathrm{MAE}=\dfrac{1}{n}\sum|p_i-y_i|$", "Typical size of an error, µg/m³", "Lower"),
        ("RMSE", r"$\mathrm{RMSE}=\sqrt{\dfrac{1}{n}\sum(p_i-y_i)^2}$", "Like MAE but punishes big misses more, µg/m³", "Lower"),
        ("MBE", r"$\mathrm{MBE}=\dfrac{1}{n}\sum(p_i-y_i)$", "Average over- (+) or under- (−) prediction, µg/m³", "Closer to 0"),
        ("NMAE", r"$\mathrm{NMAE}=\mathrm{MAE}\,/\,\bar{y}$", "MAE relative to the average concentration", "Lower"),
        ("NRMSE", r"$\mathrm{NRMSE}=100\cdot\mathrm{RMSE}\,/\,\bar{y}$", "RMSE as % of the average concentration", "Lower"),
        ("NMBE", r"$\mathrm{NMBE}=100\cdot\mathrm{MBE}\,/\,\bar{y}$", "Bias as % of the average concentration", "Closer to 0"),
        ("Slope", r"$b=\dfrac{\sum(p_i-\bar{p})(y_i-\bar{y})}{\sum(y_i-\bar{y})^2}$   (fit $p=a+b\,y$)",
         "Below 1: under-predicts high values; above 1: over-predicts them", "Closer to 1"),
        ("Intercept", r"$a=\bar{p}-b\,\bar{y}$", "Offset of the fitted line at zero concentration", "Closer to 0"),
        ("Neg. n", r"$\#\{\,i : p_i<0\,\}$", "Hours with a physically impossible negative prediction", "0"),
    ]
    top, step = 0.84, 0.074
    for x, head in [(0.03, "Metric"), (0.13, "Equation"), (0.55, "What it tells you"), (0.90, "Better")]:
        fig.text(x, top + 0.035, head, fontsize=11, fontweight="bold", color=TEXT2)
    for i, (name, eq, meaning, better) in enumerate(rows):
        y = top - i * step
        if i % 2 == 0:
            fig.patches.append(Rectangle((0.02, y - step / 2), 0.96, step, transform=fig.transFigure,
                                         color="#f4f0f8", zorder=-1))
        fig.text(0.03, y, name, fontsize=12, fontweight="bold", va="center")
        fig.text(0.13, y, eq, fontsize=12.5, va="center")
        fig.text(0.55, y, meaning, fontsize=10.5, va="center", color="#333333")
        fig.text(0.90, y, better, fontsize=11, va="center", fontweight="bold", color=RF_C)
    save("00a_Equations_error_metrics", fig)


# ------------------------------------------------------------------------------- page: equations (2/2)
def equations_page_agreement():
    fig = plt.figure(figsize=(13, 6.6))
    fig.suptitle("Agreement between correction methods (no reference needed)", x=0.03, ha="left",
                 fontsize=16, fontweight="bold")
    fig.text(0.03, 0.885, "Adapted from deSouza et al. (2022). They compared many sensors across a network; here there is "
             "one NYC sensor, so the network average is that sensor's own hourly value.", fontsize=11, color="#333333")
    fig.text(0.03, 0.845, r"$C_m(t)$ = PM$_{2.5}$ from correction method $m$ at hour $t$,  $M$ = number of methods,  "
             r"$T$ = hours,  $\bar{C}(t)$ and $s(t)$ = mean and standard deviation across methods at hour $t$.",
             fontsize=11, color="#333333")
    rows = [
        ("TRMSD", r"$\mathrm{TRMSD}_{ij}=\sqrt{\dfrac{1}{T}\sum_t\left(C_i(t)-C_j(t)\right)^2}$",
         "How far apart two methods' hourly time series are, µg/m³.\nCompare with TRMSD between the two reference monitors.",
         "Small = methods agree"),
        ("Normalized\nrange", r"$\mathrm{NR}(t)=\dfrac{\max_m C_m(t)-\min_m C_m(t)}{\bar{C}(t)}$",
         "Spread of all methods at each hour, relative to their mean.\n(deSouza use site averages; here it is per hour, plus the event average.)",
         "Small = methods agree"),
        ("Ensemble\n95% band", r"$\bar{C}(t)\ \pm\ t_{0.975,\,M-1}\ \dfrac{s(t)}{\sqrt{M}}$",
         "Uncertainty in the average of the methods (Student t).\nMethods are not independent draws, so read it as a spread band.",
         "Narrow = methods agree"),
    ]
    top, step = 0.66, 0.2
    for x, head in [(0.03, "Metric"), (0.15, "Equation"), (0.52, "What it tells you"), (0.86, "Reading")]:
        fig.text(x, top + 0.09, head, fontsize=11, fontweight="bold", color=TEXT2)
    for i, (name, eq, meaning, better) in enumerate(rows):
        y = top - i * step
        if i % 2 == 0:
            fig.patches.append(Rectangle((0.02, y - step / 2), 0.96, step, transform=fig.transFigure,
                                         color="#f4f0f8", zorder=-1))
        fig.text(0.03, y, name, fontsize=12, fontweight="bold", va="center")
        fig.text(0.15, y, eq, fontsize=13.5, va="center")
        fig.text(0.52, y, meaning, fontsize=10.5, va="center", color="#333333", linespacing=1.4)
        fig.text(0.86, y, better, fontsize=11, va="center", fontweight="bold", color=RF_C)
    fig.text(0.03, 0.06, "Agreement is not accuracy: methods can agree with each other and all be wrong. "
             "These metrics show how much the choice of correction changes the NYC smoke record.",
             fontsize=10.5, color=TEXT2, style="italic")
    save("00b_Equations_agreement_metrics", fig)


# ------------------------------------------------------------------------ page 1: date-block diagram
def date_block_diagram():
    folds = db_oof["fold"]
    fig, axes = plt.subplots(6, 3, figsize=(15, 9.2), sharex="col",
                             gridspec_kw={"hspace": 0.35, "wspace": 0.08, "height_ratios": [1.25, 1, 1, 1, 1, 1]})
    fig.suptitle("Temporal validation: how the date-block folds work (3 sites)", x=0.02, ha="left",
                 fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.952, "Each site's days with data are cut, in date order, into 5 blocks. Each round tests one block from "
             "every site, drops the day before and after it (gap), and trains on the rest.", fontsize=10.5, color="#333333")
    days_by_site = {s: train.loc[train.site.eq(s), "day"].drop_duplicates().sort_values() for s in SITES}
    for c, site in enumerate(SITES):
        days = days_by_site[site]
        first, last = days.min() - pd.Timedelta(days=1), days.max() + pd.Timedelta(days=2)
        day_fold = db_oof.loc[db_oof.site.eq(site)].groupby("day")["fold"].first()
        # Row 0: the five blocks.
        ax = axes[0, c]
        for d, f in day_fold.items():
            ax.add_patch(Rectangle((d, 0), pd.Timedelta(days=1), 1, facecolor=FOLD_C[f - 1], edgecolor="white", lw=0.8))
        # Label every run of consecutive days in a block (a block can be split by a calendar gap).
        run_start = day_fold.index[0]
        for i, (d, f) in enumerate(day_fold.items()):
            last_of_run = (i == len(day_fold) - 1 or day_fold.iloc[i + 1] != f
                           or day_fold.index[i + 1] - d > pd.Timedelta(days=1))
            if last_of_run:
                mid = run_start + (d - run_start + pd.Timedelta(days=1)) / 2
                ax.text(mid, 1.06, str(f), ha="center", va="bottom", fontsize=9, fontweight="bold",
                        color="#333333", clip_on=False)
                if i < len(day_fold) - 1:
                    run_start = day_fold.index[i + 1]
        ax.set_title(f"{SITE_LABEL[site]}  ·  {len(days)} days with data", fontsize=10.5, pad=16)
        if c == 0:
            ax.set_ylabel("Blocks", rotation=0, ha="right", va="center", fontsize=10, fontweight="bold")
        # Rows 1-5: what each round uses.
        for f in range(1, 6):
            ax = axes[f, c]
            tr, te = split_masks(db_oof, folds, f)
            site_rows = db_oof.site.eq(site)
            for d in days:
                rows = site_rows & db_oof.day.eq(d)
                if te[rows].any():
                    style = dict(facecolor=FOLD_C[f - 1], edgecolor="white")
                elif tr[rows].any():
                    style = dict(facecolor="#d9d9d9", edgecolor="white")
                else:
                    style = dict(facecolor="white", edgecolor="#555555", hatch="////")
                ax.add_patch(Rectangle((d, 0), pd.Timedelta(days=1), 1, lw=0.8, **style))
            if c == 0:
                ax.set_ylabel(f"Round {f}\ntest block {f}", rotation=0, ha="right", va="center", fontsize=9.5)
        for r in range(6):
            a = axes[r, c]
            a.set_xlim(first, last)
            a.set_ylim(0, 1)
            a.set_yticks([])
            a.spines[["left"]].set_visible(False)
        axes[5, c].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        axes[5, c].tick_params(axis="x", labelsize=8.5, rotation=0)
        axes[5, c].xaxis.set_major_locator(matplotlib.dates.AutoDateLocator(minticks=4, maxticks=7))
    handles = [Patch(facecolor="#d9d9d9", label="Train"), Patch(facecolor=FOLD_C[1], label="Test (block colour)"),
               Patch(facecolor="white", edgecolor="#555555", hatch="////", label="Gap: dropped (±1 day)"),
               Patch(facecolor="white", edgecolor="white", label="Blank = no data that day")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.01, -0.005, "The gap is by calendar day, so where a site has no data next to a test block (e.g. Atascadero, "
             "Aug 22 to Sep 14) nothing extra is dropped. Every hour is tested exactly once across the 5 rounds.",
             fontsize=8, color=TEXT2, ha="left", va="top")
    save("01_Temporal_validation_how_date_blocks_work", fig)


# ----------------------------------------------------------- page 2: date blocks + concentrations
def hour_axis(ax, rows):
    """Plot against 'hours with data' (calendar gaps removed); mark each calendar jump with a dashed line."""
    x = np.arange(len(rows))
    jumps = np.where(rows["time"].diff().dt.total_seconds().fillna(3600).to_numpy() > 6 * 3600)[0]
    for j in jumps:
        ax.axvline(j - 0.5, color="#aaaaaa", lw=0.8, ls=(0, (3, 3)), zorder=0)
    day_starts = np.where(rows["day"].ne(rows["day"].shift()).to_numpy())[0]
    step = max(1, len(day_starts) // 7)
    ticks = day_starts[::step]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rows["time"].iloc[t].strftime("%b %d") for t in ticks], fontsize=8.5)
    ax.set_xlim(-1, len(rows))
    return x, jumps


def broken_line(ax, x, y, jumps, **kw):
    y = np.asarray(y, dtype=float).copy()
    xs, ys = list(x), list(y)
    for j in sorted(jumps, reverse=True):   # insert NaN so the line does not bridge calendar gaps
        xs.insert(j, np.nan)
        ys.insert(j, np.nan)
    return ax.plot(xs, ys, **kw)


def date_blocks_with_concentrations():
    fig, axes = plt.subplots(3, 1, figsize=(14, 9.2), gridspec_kw={"hspace": 0.45})
    fig.suptitle("Where the smoke falls: reference PM₂.₅ by date block", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", y=0.995)
    fig.text(0.02, 0.955, "Hours with data, in time order (dashed lines = calendar gaps). Shading = date block. "
             "Block 2 holds Atascadero's 448 µg/m³ peak; when it is tested, training only goes up to 240 µg/m³.",
             fontsize=10.5, color="#333333")
    for ax, site in zip(axes, SITES):
        rows = db_oof[db_oof.site.eq(site)].reset_index(drop=True)
        x, jumps = hour_axis(ax, rows)
        for f in range(1, 6):
            idx = np.where(rows["fold"].eq(f))[0]
            if len(idx):
                ax.axvspan(idx.min() - 0.5, idx.max() + 0.5, color=FOLD_C[f - 1], alpha=0.16, lw=0)
                ax.text((idx.min() + idx.max()) / 2, 1.02, f"Block {f}", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=8.5, color=TEXT2)
        broken_line(ax, x, rows["reference"], jumps, color=REF_C, lw=1.4)
        peak = rows["reference"].idxmax()
        ax.annotate(f"max {rows['reference'].max():.0f}", (x[peak], rows["reference"].max()), xytext=(6, -2),
                    textcoords="offset points", fontsize=9, color=REF_C, va="top")
        ax.set_title(SITE_LABEL[site], loc="left", pad=16)
        ax.set_ylabel("Reference PM₂.₅\n(µg/m³)")
        ax.grid(axis="y", color=GRID)
    save("02_Temporal_validation_blocks_and_smoke_concentrations", fig)


# --------------------------------------------------------------------- metric grid (pages 3 and 6)
def label_bar(ax, bar, v, col, size=7.5):
    txt = f"{v:.0f}" if col == "negative_hours" else (f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}")
    ax.annotate(txt, (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 2 if v >= 0 else -2),
                textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=size, color="#333333")


def style_metric_axis(ax, col, name, better, ideal, values):
    if ideal is not None:
        ax.axhline(ideal, color="#555555", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.set_title(name, fontsize=10.5, pad=15)
    ax.text(0.5, 1.01, better, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=TEXT2,
            style="italic")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.margins(y=0.18)
    if col == "negative_hours":
        ax.set_ylim(0, max(1, max(values) * 1.3))
        if max(values) == 0:
            ax.text(0.5, 0.5, "No negative predictions\nin any test", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color=TEXT2)


def metric_grid(met, order, xlabels, title, subtitle, stem, footnote=None, xlabel=None):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), gridspec_kw={"hspace": 0.62, "wspace": 0.3})
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.955, subtitle, fontsize=10.5, color="#333333")
    x = np.arange(len(order))
    width = 0.38
    for ax, (col, name, better, ideal) in zip(axes.flat, METRICS):
        all_vals = []
        for k, (model, colour) in enumerate([("RF", RF_C), ("NN", NN_C)]):
            vals = [met.loc[met.model.eq(model) & met.evaluation.eq(e), col].iloc[0] for e in order]
            all_vals += vals
            bars = ax.bar(x + (k - 0.5) * width, vals, width * 0.92, color=colour, label=model, zorder=2)
            label_bar(ax, bars[-1], vals[-1], col)   # numbers only on the pooled "All" bars
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.5 if len(order) > 4 else 7.8)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT2, labelpad=2)
        ax.axvspan(len(order) - 1.5, len(order) - 0.5, color="#f2f2f2", zorder=0)   # "All" column
        style_metric_axis(ax, col, name, better, ideal, all_vals)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.legend(handles=[Patch(color=RF_C, label="Random forest (RF)"), Patch(color=NN_C, label="Neural network (NN)"),
                       plt.Line2D([], [], color="#555555", ls=(0, (4, 3)), label="Ideal value"),
                       Patch(color="#f2f2f2", label="All held-out hours\npooled (value shown)")],
              loc="center", frameon=False, fontsize=11)
    if footnote:
        footer(fig, footnote)
    save(stem, fig)


# -------------------------------------------------------- held-out predictions (pages 4 and 7)
def held_out_series(oof, title, subtitle, stem, shade_folds):
    fig, axes = plt.subplots(3, 1, figsize=(14, 9.4), gridspec_kw={"hspace": 0.5})
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.955, subtitle, fontsize=10.5, color="#333333")
    for ax, site in zip(axes, SITES):
        rows = oof[oof.site.eq(site)].reset_index(drop=True)
        x, jumps = hour_axis(ax, rows)
        if shade_folds:
            for f in range(1, 6):
                idx = np.where(rows["fold"].eq(f))[0]
                if len(idx):
                    ax.axvspan(idx.min() - 0.5, idx.max() + 0.5, color=FOLD_C[f - 1], alpha=0.12, lw=0)
        broken_line(ax, x, rows["reference"], jumps, color=REF_C, lw=2, label="Reference (BAM-1020)")
        broken_line(ax, x, rows["RF"], jumps, color=RF_C, lw=1.4, label="RF (held out)")
        broken_line(ax, x, rows["NN"], jumps, color=NN_C, lw=1.4, ls=(0, (5, 2)), label="NN (held out)")
        rf_rmse = np.sqrt(np.mean((rows.RF - rows.reference) ** 2))
        nn_rmse = np.sqrt(np.mean((rows.NN - rows.reference) ** 2))
        ax.set_title(f"{SITE_LABEL[site]}   ·   RMSE: RF {rf_rmse:.1f}, NN {nn_rmse:.1f} µg/m³", loc="left")
        ax.set_ylabel("PM₂.₅ (µg/m³)")
        ax.grid(axis="y", color=GRID)
    axes[0].legend(loc="upper left", frameon=False, ncol=3)
    save(stem, fig)


# ------------------------------------------------------------------ page 5: leave-one-site-out diagram
def loso_diagram():
    fig, ax = plt.subplots(figsize=(13, 6.4))
    fig.suptitle("Spatial validation: leave one site out (3 sites)", x=0.02, ha="left", fontsize=16,
                 fontweight="bold")
    fig.text(0.02, 0.9, "Each round trains on two whole sites and tests on the third, which the model has never seen. "
             "The sites share no days (2018, 2019, 2020), so no gap is needed.", fontsize=10.5, color="#333333")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    hours = train.groupby("site").size()
    peak = train.groupby("site")["reference"].max()
    for c, site in enumerate(SITES):
        ax.text(3.2 + c * 3.2, 3.95, f"{SITE_LABEL[site]}\n{hours[site]:,} h · max {peak[site]:.0f} µg/m³",
                ha="center", va="center", fontsize=10, fontweight="bold")
    for r, held in enumerate(SITES):
        y = 2.9 - r * 1.15
        ax.text(0.15, y + 0.35, f"Round {r + 1}", fontsize=11, fontweight="bold", va="center")
        tr_hours = hours.drop(held).sum()
        tr_max = peak.drop(held).max()
        ax.text(0.15, y, f"train {tr_hours:,} h\n(max {tr_max:.0f} µg/m³)", fontsize=9, va="center", color=TEXT2)
        for c, site in enumerate(SITES):
            test = site == held
            ax.add_patch(Rectangle((1.8 + c * 3.2, y - 0.4), 2.8, 0.8, facecolor=LOSO_C if test else "#d9d9d9",
                                   edgecolor="white", lw=2))
            ax.text(3.2 + c * 3.2, y, "TEST" if test else "train", ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white" if test else "#333333")
    ax.text(6.5, -0.05, "Round 1 is the stress test: the models train only on light smoke (≤ 58 µg/m³) and are asked "
            "to predict Atascadero's heavy smoke (up to 448 µg/m³).", ha="center", fontsize=10, color=TEXT2,
            style="italic")
    save("05_Spatial_validation_how_leave_one_site_out_works", fig)


# --------------------------------------------------------------------- page 8: comparison
def comparison_page():
    pooled = combined[combined.evaluation.eq("pooled held-out")]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), gridspec_kw={"hspace": 0.62, "wspace": 0.3})
    fig.suptitle("New days vs. new places: pooled validation scores (3 sites, all 1,569 hours)", x=0.02, ha="left",
                 fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.955, "Date blocks test new days at sites the model trained on; leave one site out tests a site it "
             "never saw. A big drop means the model leans on knowing the site.", fontsize=10.5, color="#333333")
    schemes = [("Date blocks (new days)", DATE_C), ("Leave one site out (new places)", LOSO_C)]
    x = np.arange(2)
    width = 0.38
    for ax, (col, name, better, ideal) in zip(axes.flat, METRICS):
        all_vals = []
        for k, (scheme, colour) in enumerate(schemes):
            vals = [pooled.loc[pooled.model.eq(m) & pooled.validation.eq(scheme), col].iloc[0] for m in ["RF", "NN"]]
            all_vals += vals
            bars = ax.bar(x + (k - 0.5) * width, vals, width * 0.92, color=colour, zorder=2)
            for b, v in zip(bars, vals):
                label_bar(ax, b, v, col, size=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["RF", "NN"], fontsize=10, fontweight="bold")
        style_metric_axis(ax, col, name, better, ideal, all_vals)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.legend(handles=[Patch(color=DATE_C, label="Date blocks (new days)"),
                       Patch(color=LOSO_C, label="Leave one site out (new places)"),
                       plt.Line2D([], [], color="#555555", ls=(0, (4, 3)), label="Ideal value")],
              loc="center", frameon=False, fontsize=11)
    save("08_Comparison_date_blocks_vs_leave_one_site_out", fig)


# --------------------------------------------------------------------- page 8b: per-site comparison
def by_site_figure(st, groups, names, schemes, title, subtitle, stem):
    """RMSE per site under both schemes, with the number of scored hours beside each site name.

    st: one row per site (evaluation) x model x validation, with n and RMSE.  groups: [(heading or None, [sites])].
    names: site -> axis label.  schemes: (date-block name, held-out name), as written in st.validation.
    """
    db, held = schemes
    sites = [s for _, members in groups for s in members]
    hours = st.groupby("evaluation")["n"].agg(["min", "max"]).loc[sites]
    assert hours["min"].eq(hours["max"]).all()   # both schemes and both models score the same hours
    height = 0.36 * len(sites) + 3.4
    fig, axes = plt.subplots(1, 2, figsize=(14, height), sharey=True, sharex=True, gridspec_kw={"wspace": 0.06})
    fig.subplots_adjust(top=min(0.88, 1 - 1.05 / height))   # room for the title lines on short figures
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", y=1.0)
    fig.text(0.02, 1 - 0.5 / height, subtitle, fontsize=10.5, color="#333333", va="top")
    y, ypos, heads = 0.0, {}, []
    for heading, members in groups:
        if heading:
            heads.append((heading, y))
        y += 0.9 if heading else 0.5
        for s in members:
            ypos[s] = y
            y += 1
        y += 0.3 if heading else 0
    for ax, model, colour in zip(axes, ["RF", "NN"], [RF_C, NN_C]):
        for s in sites:
            a = st.loc[st.model.eq(model) & st.validation.eq(db) & st.evaluation.eq(s), "RMSE"].iloc[0]
            b = st.loc[st.model.eq(model) & st.validation.eq(held) & st.evaluation.eq(s), "RMSE"].iloc[0]
            ax.plot([a, b], [ypos[s]] * 2, color="#bbbbbb", lw=1.5, zorder=1)
            ax.scatter([a], [ypos[s]], color=DATE_C, s=42, zorder=3)
            ax.scatter([b], [ypos[s]], color=LOSO_C, s=42, marker="D", zorder=3)
            ax.annotate(f"{b:.0f}" if b >= 10 else f"{b:.1f}", (max(a, b), ypos[s]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color="#333333")
        ax.set_xlim(0, st["RMSE"].max() * 1.1)   # plain linear axis from 0: line length = change in µg/m³
        ax.set_ylim(y, -0.2)
        ax.grid(axis="x", color=GRID)
        ax.set_title("Random forest" if model == "RF" else "Neural network", loc="left", color=colour)
        ax.set_xlabel("RMSE (µg/m³)")
        for heading, yh in heads:
            ax.text(0.0, yh + 0.35, heading, transform=ax.get_yaxis_transform(), fontsize=9.5, fontweight="bold",
                    va="center", color="#333333")
    axes[0].set_yticks([ypos[s] for s in sites])
    axes[0].set_yticklabels([f"{names[s]}  (n = {hours.loc[s, 'min']:,})" for s in sites], fontsize=8.5)
    axes[0].tick_params(axis="y", length=0)
    axes_height = height * axes[0].get_position().height   # inches; keeps the legend clear of the axis label
    axes[1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=DATE_C, label=db),
                            plt.Line2D([], [], marker="D", ls="", color=LOSO_C, label=held + " (value shown)")],
                   loc="upper center", bbox_to_anchor=(0, min(-0.09, -0.6 / axes_height)), ncol=2, frameon=False,
                   fontsize=10)
    save(stem, fig)


def per_site_page():
    schemes = ("Date blocks (new days)", "Leave one site out (new places)")
    rows = []
    for scheme, oof in zip(schemes, (db_oof, lo_oof)):
        for site in SITES:
            at = oof[oof.site.eq(site)]
            for model in ["RF", "NN"]:
                rows.append(dict(validation=scheme, evaluation=site, model=model, n=len(at),
                                 RMSE=np.sqrt(np.mean((at[model] - at["reference"]) ** 2))))
    st = pd.DataFrame(rows)
    # Check: the held-out-site values match the notebook's validation_metrics.csv.
    for r in st[st.validation.eq(schemes[1])].itertuples():
        saved = lo_met[lo_met.model.eq(r.model) & lo_met.evaluation.eq(LOSO_NAME[r.evaluation])].iloc[0]
        assert saved.n == r.n and abs(saved.RMSE - r.RMSE) < 1e-9
    by_site_figure(st, [(None, SITES)], LOSO_NAME, schemes,
                   "Which sites suffer when they are unseen? RMSE by site (3 sites)",
                   "Same hours under both schemes; n = hours scored at each site. A long line = the model does much worse "
                   "at that site when it has never seen it.", "08b_Comparison_by_site")


# ------------------------------------------------------------------- NYC agreement (pages 9-11)
MODEL_COLUMNS = {"RF · CA + MT (3 sites)": "RF (CA + MT, 3 sites)", "NN · CA + MT (3 sites)": "NN (CA + MT, 3 sites)",
                 "RF · All smoke-study sites (15)": "RF (all smoke, 15 sites)",
                 "NN · All smoke-study sites (15)": "NN (all smoke, 15 sites)",
                 "RF · Full Barkjohn release": "RF (full Barkjohn release)",
                 "NN · Full Barkjohn release": "NN (full Barkjohn release)"}
nyc = pd.read_csv(NYC_FILE)
_models = pd.read_csv(NYC_MODELS).rename(columns=MODEL_COLUMNS)
assert (_models["Datetime UTC"].to_numpy() == nyc["Datetime UTC"].to_numpy()).all()
nyc = pd.concat([nyc, _models[list(MODEL_COLUMNS.values())]], axis=1)
nyc["time"] = pd.to_datetime(nyc["Datetime NYC"].str[:19])
REFS = {"Queens T640": "Queens College (736)", "Elizabeth BAM": "Elizabeth BAM (183)"}
SLIDE_METHODS = {"Raw ATM": "Raw ATM", "Hojeily hybrid": "Hojeily hybrid", "Holder CF1 + T": "Holder smoke CF1 + T",
                 "Barkjohn 2022": "Barkjohn 2022",
                 "RF · 3 sites": "RF (CA + MT, 3 sites)", "NN · 3 sites": "NN (CA + MT, 3 sites)",
                 "RF · 15 sites": "RF (all smoke, 15 sites)", "NN · 15 sites": "NN (all smoke, 15 sites)",
                 "RF · full release": "RF (full Barkjohn release)", "NN · full release": "NN (full Barkjohn release)"}
ALL_METHODS = ["Raw ATM", "Holder smoke CF1 + T", "Barkjohn 2022", "Hojeily hybrid", "RF (CA + MT, 3 sites)",
               "NN (CA + MT, 3 sites)", "RF (all smoke, 15 sites)", "NN (all smoke, 15 sites)",
               "RF (full Barkjohn release)", "NN (full Barkjohn release)"]
ENSEMBLE = [m for m in ALL_METHODS if m != "Raw ATM"]   # the nine corrections (raw output is not a correction)


def trmsd(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def nyc_trmsd():
    # CSV: every pair of the 10 outputs (raw ATM + nine corrections) and 2 references, for F1, F2 and F1 + F2.
    cols = ALL_METHODS + list(REFS.values())
    rows = []
    for event, members in {"F1": ["F1"], "F2": ["F2"], "F1 + F2": ["F1", "F2"]}.items():
        h = nyc["event"].isin(members)
        for i in cols:
            for j in cols:
                rows.append(dict(event=event, series_1=i, series_2=j, TRMSD_ug_m3=trmsd(nyc.loc[h, i], nyc.loc[h, j])))
    pd.DataFrame(rows).to_csv(OUT / "NYC_TRMSD_all_pairs.csv", index=False)

    labels = list(REFS) + list(SLIDE_METHODS)
    source = list(REFS.values()) + list(SLIDE_METHODS.values())
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw={"wspace": 0.42})
    fig.suptitle("How much does the choice of correction change the NYC record?  TRMSD between hourly series",
                 x=0.02, ha="left", fontsize=16, fontweight="bold", y=1.0)
    ref_gap = {e: trmsd(nyc.loc[nyc.event.eq(e), source[0]], nyc.loc[nyc.event.eq(e), source[1]]) for e in ["F1", "F2"]}
    fig.text(0.02, 0.935, f"µg/m³; darker = further apart (each event has its own colour scale). For scale: the two "
             f"reference monitors differ by {ref_gap['F1']:.1f} µg/m³ in F1 and {ref_gap['F2']:.1f} µg/m³ in F2 "
             f"(top-left cell).", fontsize=10.5, color="#333333")
    for ax, event in zip(axes, ["F1", "F2"]):
        h = nyc["event"].eq(event)
        mat = np.array([[trmsd(nyc.loc[h, a], nyc.loc[h, b]) for b in source] for a in source])
        # Lower triangle only, without the empty first row and last column.
        shown = np.where(np.tril(np.ones_like(mat, dtype=bool), k=-1), mat, np.nan)[1:, :-1]
        im = ax.imshow(shown, cmap="Purples", vmin=0, vmax=np.nanmax(shown))
        for i in range(shown.shape[0]):
            for j in range(i + 1):
                v = shown[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * np.nanmax(shown) else "#191919")
        ax.set_xticks(range(len(labels) - 1))
        ax.set_yticks(range(len(labels) - 1))
        ax.set_xticklabels(labels[:-1], rotation=55, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels[1:], fontsize=8.5)
        ax.axhline(0.5, color="#191919", lw=1)
        ax.axvline(1.5, color="#191919", lw=1)
        ax.set_title(f"{event} ({'June 6–9' if event == 'F1' else 'June 28–30'}, {h.sum()} h)")
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("TRMSD (µg/m³)")
        cb.outline.set_visible(False)
    footer(fig, "Full matrix for raw ATM, the nine corrections and both references, including F1 + F2 pooled: "
                "NYC_TRMSD_all_pairs.csv")
    save("09_NYC_TRMSD_between_methods", fig)


def nyc_spread():
    values = nyc[ENSEMBLE].to_numpy(dtype=float)
    M = values.shape[1]
    mean, sd = values.mean(axis=1), values.std(axis=1, ddof=1)
    half = stats.t.ppf(0.975, M - 1) * sd / np.sqrt(M)
    nr = (values.max(axis=1) - values.min(axis=1)) / mean
    hourly = nyc[["event", "Datetime NYC", "Queens College (736)", "Elizabeth BAM (183)"]].assign(
        ensemble_mean=mean, ensemble_sd=sd, CI95_low=mean - half, CI95_high=mean + half,
        method_min=values.min(axis=1), method_max=values.max(axis=1), normalized_range=nr,
        Queens_inside_CI=(nyc["Queens College (736)"] >= mean - half) & (nyc["Queens College (736)"] <= mean + half),
        BAM_inside_CI=(nyc["Elizabeth BAM (183)"] >= mean - half) & (nyc["Elizabeth BAM (183)"] <= mean + half))
    hourly.to_csv(OUT / "NYC_ensemble_spread_hourly.csv", index=False)

    summary = []
    for event in ["F1", "F2"]:
        h = nyc["event"].eq(event).to_numpy()
        means = values[h].mean(axis=0)   # each method's event-average
        summary.append(dict(event=event, methods=M, event_NR=(means.max() - means.min()) / means.mean(),
                            hourly_NR_median=np.median(nr[h]), hourly_NR_max=nr[h].max(),
                            Queens_hours_inside_CI=int(hourly.Queens_inside_CI[h].sum()),
                            BAM_hours_inside_CI=int(hourly.BAM_inside_CI[h].sum()), hours=int(h.sum())))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "NYC_spread_summary.csv", index=False)

    widths = {"F1": 96, "F2": 72}
    # Page 10: normalized range per hour.
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.2), sharey="row",
                             gridspec_kw={"width_ratios": [96, 72], "height_ratios": [1, 1.1], "hspace": 0.38,
                                          "wspace": 0.05})
    fig.suptitle(f"When do the {M} corrections disagree?  Normalized range per hour", x=0.02, ha="left",
                 fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.95, "Top: spread of the methods relative to their mean (0.5 = the spread is half the average). "
             "Bottom: the reference monitors, for context.\nNR jumps when concentrations are low (a small mean in the "
             "denominator), e.g. late June 9 and early June 28; in µg/m³ the methods differ most at the F1 peak.",
             fontsize=10.5, color="#333333", va="top")
    for c, event in enumerate(["F1", "F2"]):
        h = nyc["event"].eq(event).to_numpy()
        t = nyc.loc[h, "time"]
        s = summary.set_index("event").loc[event]
        ax = axes[0, c]
        ax.plot(t, nr[h], color=RF_C, lw=1.8)
        ax.fill_between(t, 0, nr[h], color=RF_C, alpha=0.12, lw=0)
        ax.set_title(f"{event}  ·  event-average NR {s.event_NR:.2f}  ·  hourly median {s.hourly_NR_median:.2f}",
                     loc="left", fontsize=10.5)
        ax.grid(axis="y", color=GRID)
        ax = axes[1, c]
        ax.plot(t, nyc.loc[h, "Queens College (736)"], color=REF_C, lw=1.6, label="Queens (Teledyne T640)")
        ax.plot(t, nyc.loc[h, "Elizabeth BAM (183)"], color=BAM_C, lw=1.6, label="Elizabeth BAM")
        ax.grid(axis="y", color=GRID)
        for a in axes[:, c]:
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
            a.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    axes[0, 0].set_ylabel("Normalized range")
    axes[1, 0].set_ylabel("Reference PM₂.₅ (µg/m³)")
    axes[1, 1].legend(frameon=False, loc="upper right")
    for a in axes[:, 1]:
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
    footer(fig, "Methods: the nine corrections (raw ATM excluded). "
                "Hourly values: NYC_ensemble_spread_hourly.csv; summary: NYC_spread_summary.csv")
    save("10_NYC_normalized_range_by_hour", fig)

    # Page 11: ensemble band with both references.
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True,
                             gridspec_kw={"width_ratios": [96, 72], "wspace": 0.05})
    fig.suptitle(f"Ensemble of {M} corrections vs. the reference monitors", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", y=1.02)
    fig.text(0.02, 0.945, "Dark band: 95% interval of the methods' mean (Student t).  Light band: lowest to highest "
             "method.  Lines: the two references.", fontsize=10.5, color="#333333")
    for ax, event in zip(axes, ["F1", "F2"]):
        h = nyc["event"].eq(event).to_numpy()
        t = nyc.loc[h, "time"]
        s = summary.set_index("event").loc[event]
        ax.fill_between(t, values[h].min(axis=1), values[h].max(axis=1), color=DATE_C, alpha=0.13, lw=0,
                        label="Range of methods")
        ax.fill_between(t, (mean - half)[h], (mean + half)[h], color=DATE_C, alpha=0.45, lw=0,
                        label="Ensemble 95% interval")
        ax.plot(t, mean[h], color=DATE_C, lw=1.4, label="Ensemble mean")
        ax.plot(t, nyc.loc[h, "Queens College (736)"], color=REF_C, lw=1.8, label="Queens (Teledyne T640)")
        ax.plot(t, nyc.loc[h, "Elizabeth BAM (183)"], color=BAM_C, lw=1.8, label="Elizabeth BAM")
        ax.set_title(f"{event}  ·  hours inside the 95% band: Queens {int(s.Queens_hours_inside_CI)}/{int(s.hours)}, "
                     f"BAM {int(s.BAM_hours_inside_CI)}/{int(s.hours)}", loc="left", fontsize=10.5)
        ax.grid(axis="y", color=GRID)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    axes[0].set_ylabel("PM₂.₅ (µg/m³)")
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    footer(fig, "The methods share inputs and training data, so they are not independent: treat the 95% band as a "
                "measure of how tightly the methods agree, not as a strict confidence interval.")
    save("11_NYC_ensemble_band_vs_references", fig)
    return summary


# ------------------------------------------------------------------------------------------ build
# plot_regional_validation_large.py imports this file for the equations and NYC pages, so the 3-site
# report is only built when this file is run directly.
def main():
    combined[keep].to_csv(OUT / "Validation_metrics_3_sites_date_blocks_vs_leave_one_site_out.csv", index=False)
    equations_page_accuracy()
    equations_page_agreement()
    date_block_diagram()
    date_blocks_with_concentrations()
    metric_grid(db_met, [f"fold {i}" for i in range(1, 6)] + ["pooled held-out"],
                ["1", "2", "3", "4", "5", "All"],
                "Temporal validation results by date block (3 sites)",
                "Each block tested by models trained on the other blocks. 'All' = every held-out hour pooled. "
                "Block 2 contains the 448 µg/m³ peak.",
                "03_Temporal_validation_results_by_block", xlabel="Test block")
    held_out_series(db_oof, "Temporal validation: held-out predictions vs. reference",
                    "Every prediction was made by a model that never trained on that block (shading = block). "
                    "RF flattens out at the Atascadero peak; NN keeps rising.",
                    "04_Temporal_validation_held_out_predictions", shade_folds=True)
    loso_diagram()
    metric_grid(lo_met, [LOSO_NAME[s] for s in SITES] + ["pooled held-out"],
                ["Atascadero", "Missoula", "Pinehurst", "All"],
                "Spatial validation results by held-out site (3 sites)",
                "Each site tested by models trained only on the other two sites. 'All' = every held-out hour pooled.",
                "06_Spatial_validation_results_by_held_out_site", xlabel="Held-out site")
    held_out_series(lo_oof, "Spatial validation: held-out predictions vs. reference",
                    "Each site predicted by models trained only on the other two. Atascadero: RF cannot go above its "
                    "training range. Missoula: NN errors follow humidity (training RH ≤ 59%, Missoula up to 77%).",
                    "07_Spatial_validation_held_out_predictions", shade_folds=False)
    comparison_page()
    per_site_page()
    nyc_trmsd()
    spread_summary = nyc_spread()

    pdf_path = OUT / "Validation and Method Agreement Report.pdf"
    with PdfPages(pdf_path) as pdf:
        for stem, fig in pages:
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
    print("Wrote", pdf_path)
    print(spread_summary.round(3).to_string(index=False))
    for stem, _ in pages:
        print("  ", stem + ".png")


if __name__ == "__main__":
    main()
