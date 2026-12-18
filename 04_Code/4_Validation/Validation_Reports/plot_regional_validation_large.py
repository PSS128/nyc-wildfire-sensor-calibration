"""Validation report for the larger training sets: temporal (date-block) vs regional (leave-one-region-out)
validation of the RF and NN. Same layout as the 3-site report (the NYC agreement pages are in that report only).

    python plot_regional_validation_large.py 15_sites
    python plot_regional_validation_large.py full_release

Reads results that already exist (nothing is retrained here):
  date blocks  15 sites:     03_Results/Trained_Models/15_Sites/{RF,NN}/*_OOF_predictions.csv
               full release: 03_Results/Trained_Models/Full_Release/{RF,NN}/fold_5_predictions.csv
                             (the original analysis only validated date block 5)
  regions      03_Results/RF_NN_Notebook_Outputs/regions_<set>/   (RF_NN_Barkjohn_Calibration.ipynb, FOLD_SCHEME="regions")

Writes a PDF, a PNG per page and CSVs to
  03_Results/Validation_Reports/15_sites/   (includes Held_out_predictions_15_sites_date_blocks_and_regions.csv)
  03_Results/Validation_Reports/full_release/
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Rectangle

import plot_validation_report as base   # shared styling, equations pages and NYC agreement pages
from plot_validation_report import (DATE_C, FOLD_C, GRID, LOSO_C, METRICS, NN_C, RF_C, TEXT2, footer, label_bar,
                                    style_metric_axis)

SET = sys.argv[1] if len(sys.argv) > 1 else "15_sites"
ROOT, RUNS = base.ROOT, base.RUNS
SAVED = ROOT / "03_Results/Trained_Models"
CONFIG = {
    "15_sites": dict(
        label="15 sites", folder="15_sites", run="regions_15_sites",
        train_file=ROOT / "02_Prepared_Datasets/Barkjohn_15_Sites/Barkjohn_15_sites_hourly.csv",
        rename={"city": "site", "PA": "CF1", "ref": "reference"}),
    "full_release": dict(
        label="all sites", folder="full_release", run="regions_full_release",
        train_file=ROOT / "02_Prepared_Datasets/Barkjohn_Full_Release/Barkjohn_full_release_hourly.csv",
        rename={"city": "site", "EPA reference": "reference", "CV_fold": "block"}),
}[SET]
LABEL = CONFIG["label"]
OUT = ROOT / "03_Results/Validation_Reports" / CONFIG["folder"]
if len(sys.argv) > 3:   # optional, for testing: other runs folder and output folder
    RUNS, OUT = Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
base.OUT = OUT          # the shared page functions save into this folder
base.pages.clear()


def metrics(prediction, reference):
    """Same definitions as the notebook (section 7)."""
    p, y = np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float)
    error = p - y
    y_mean, p_mean = y.mean(), p.mean()
    s_yy, s_pp = np.sum((y - y_mean) ** 2), np.sum((p - p_mean) ** 2)
    s_py = np.sum((p - p_mean) * (y - y_mean))
    mae, rmse, mbe = np.mean(np.abs(error)), np.sqrt(np.mean(error ** 2)), np.mean(error)
    slope = s_py / s_yy
    return {"n": len(y), "reference_mean": y_mean, "predicted_mean": p_mean,
            "r2": s_py ** 2 / (s_yy * s_pp), "R2": 1 - np.sum(error ** 2) / s_yy,
            "MAE": mae, "RMSE": rmse, "MBE": mbe,
            "NMAE": mae / y_mean, "NRMSE_percent": 100 * rmse / y_mean, "NMBE_percent": 100 * mbe / y_mean,
            "slope": slope, "intercept": p_mean - slope * y_mean, "negative_hours": int(np.sum(p < 0))}


# ----------------------------------------------------------------------------------------------- data
data = pd.read_csv(CONFIG["train_file"]).rename(columns=CONFIG["rename"])
if SET == "15_sites":
    rf = pd.read_csv(SAVED / "15_Sites/RF/RF_all_smoke_source_OOF_predictions.csv")
    nn = pd.read_csv(SAVED / "15_Sites/NN/NN_all_smoke_source_OOF_predictions.csv")
    rf = rf.rename(columns={"city": "site", "CV_fold": "block", "RF_all_smoke_OOF_ug_m3": "RF_db"})
    nn = nn.rename(columns={"city": "site", "NN_all_smoke_OOF_ug_m3": "NN_db"})
    data = data.merge(rf[["site", "hr", "block", "RF_db"]], on=["site", "hr"], validate="one_to_one")
    data = data.merge(nn[["site", "hr", "NN_db"]], on=["site", "hr"], validate="one_to_one")
else:
    for model in ["RF", "NN"]:
        saved = pd.read_csv(SAVED / f"Full_Release/{model}/fold_5_predictions.csv")
        saved = saved.rename(columns={"city": "site", "prediction": f"{model}_db"})
        data = data.merge(saved[["site", "hr", f"{model}_db"]], on=["site", "hr"], how="left", validate="one_to_one")

run_dir = RUNS / CONFIG["run"]
settings = json.loads((run_dir / "run_settings.json").read_text(encoding="utf-8"))
REGIONS = settings["regions"][SET]                       # region name -> site labels, in fold order
REGION_NAMES = list(REGIONS)
TESTED = settings["validation_folds"][SET]
TESTED = list(range(1, len(REGIONS) + 1)) if TESTED == "all" else list(TESTED)
site_region = {s: r for r, sites in REGIONS.items() for s in sites}

reg = pd.read_csv(run_dir / f"validation_held_out_predictions_{SET}.csv")
reg = reg.rename(columns={"fold": "region_fold", "held_out": "region", "RF": "RF_reg", "NN": "NN_reg",
                          "reference": "reference_check"})
data = data.merge(reg[["site", "hr", "region_fold", "region", "RF_reg", "NN_reg", "reference_check"]],
                  on=["site", "hr"], validate="one_to_one")
assert len(data) == len(reg) and np.allclose(data["reference"], data["reference_check"])
data["time"] = pd.to_datetime(data["hr"])
data["day"] = data["time"].dt.normalize()
BLOCKS = sorted(data.loc[data["RF_db"].notna(), "block"].unique().astype(int))

# Site order for the per-site pages: by region, then by name.
SITE_ORDER = [s for r in REGION_NAMES for s in sorted(REGIONS[r])]
assert set(SITE_ORDER) == set(data["site"])

# Check: metrics recomputed here match the notebook's validation_metrics.csv.
run_metrics = pd.read_csv(run_dir / "validation_metrics.csv")
run_metrics = run_metrics[run_metrics.training_set.eq(SET)]
for _, row in run_metrics.iterrows():
    rows = data[f"{row.model}_reg"].notna() if row.evaluation == "pooled held-out" else data["region"].eq(row.evaluation)
    assert abs(metrics(data.loc[rows, f"{row.model}_reg"], data.loc[rows, "reference"])["RMSE"] - row.RMSE) < 1e-9


def wrap(text, width=16):
    return "\n".join(textwrap.wrap(text, width))


# Short region names for crowded axes.
SHORT = {"Sierra / Central Valley": "Sierra /\nC. Valley", "Central coast / northern valley": "C. coast /\nN. valley",
         "Interior West / East": "Interior W.\n/ East", "Pacific NW and far-northern CA": "Pacific NW /\nfar-N. CA",
         "Rest of California": "Rest of\nCalifornia", "Interior West": "Interior\nWest"}


def pair_labels(ax, bars_rf, bars_nn, i, col):
    """Value labels for one RF/NN pair, pushed apart so they never overlap."""
    for bars, ha, side in ((bars_rf, "right", 1), (bars_nn, "left", 0)):
        b = bars[i]
        v = b.get_height()
        txt = f"{v:.0f}" if col == "negative_hours" else (f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}")
        ax.annotate(txt, (b.get_x() + side * b.get_width(), v), xytext=(0, 2 if v >= 0 else -2),
                    textcoords="offset points", ha=ha, va="bottom" if v >= 0 else "top", fontsize=7.5,
                    color="#333333")


# ------------------------------------------------------------------------------- metrics tables
rows_out = []


def add(validation, level, evaluation, mask, model, extra=None):
    col = f"{model}_{'db' if validation.startswith('Date') else 'reg'}"
    m = metrics(data.loc[mask, col], data.loc[mask, "reference"])
    rows_out.append(dict(validation=validation, level=level, evaluation=evaluation, model=model, **(extra or {}), **m))
    return m


DB, RG = "Date blocks (new days)", "Leave one region out (new places)"
db_has, rg_has = data["RF_db"].notna(), data["RF_reg"].notna()
shared = db_has & rg_has
temporal, spatial = {}, {}
for model in ["RF", "NN"]:
    for b in BLOCKS:
        temporal[(model, f"Block {b}")] = add(DB, "block", f"Block {b}", data["block"].eq(b), model)
    temporal[(model, "All")] = add(DB, "pooled", "pooled held-out", db_has, model)
    for k in TESTED:
        name = REGION_NAMES[k - 1]
        tr_max = data.loc[~data["region"].eq(name), "reference"].max()
        spatial[(model, name)] = add(RG, "region", name, data["region"].eq(name), model,
                                     dict(train_reference_max=tr_max))
    spatial[(model, "All")] = add(RG, "pooled", "pooled held-out", rg_has, model)
    for validation in (DB, RG):
        add(validation, "pooled (shared hours)", "hours tested by both schemes", shared, model)
        for site in SITE_ORDER:
            at = shared & data["site"].eq(site)
            if at.sum() >= 3:
                add(validation, "site (shared hours)", site, at, model)
table = pd.DataFrame(rows_out)
table.to_csv(OUT / f"Validation_metrics_{SET}_date_blocks_vs_leave_one_region_out.csv", index=False)
data[["site", "hr", "CF1", "RH", "reference", "block", "region", "RF_db", "NN_db", "RF_reg", "NN_reg"]].rename(
    columns={"RF_db": "RF_date_blocks", "NN_db": "NN_date_blocks", "RF_reg": "RF_leave_region_out",
             "NN_reg": "NN_leave_region_out", "block": "date_block"}).to_csv(
    OUT / f"Held_out_predictions_{SET}_date_blocks_and_regions.csv", index=False)


# ------------------------------------------------------------------------------- shared helpers
def site_rows(ax_list):
    """y positions for SITE_ORDER with a gap and a heading for each region."""
    y, ypos, heads = 0.0, {}, []
    for r in REGION_NAMES:
        heads.append((r, y))
        y += 0.9
        for s in sorted(REGIONS[r]):
            ypos[s] = y
            y += 1
        y += 0.35
    for ax in ax_list:
        ax.set_ylim(y, -0.2)
    return ypos, heads


def runs_of(values):
    """(start, end, value) for each run of equal consecutive values."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((start, i, values[start]))
            start = i
    return out


def metric_grid(groups, title, subtitle, stem, xlabel, shade_last=True, footnote=None):
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), gridspec_kw={"hspace": 0.7, "wspace": 0.3})
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.02, 0.955, subtitle, fontsize=10.5, color="#333333")
    x = np.arange(len(groups))
    width = 0.38
    for ax, (col, name, better, ideal) in zip(axes.flat, METRICS):
        all_vals = []
        drawn = []
        for k, (model, colour) in enumerate([("RF", RF_C), ("NN", NN_C)]):
            vals = [g[1 + k][col] for g in groups]
            all_vals += vals
            drawn.append(ax.bar(x + (k - 0.5) * width, vals, width * 0.92, color=colour, zorder=2))
        for i in range(len(groups)):
            if len(groups) <= 2 or i == len(groups) - 1:
                pair_labels(ax, drawn[0], drawn[1], i, col)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.5 if len(groups) > 4 else 7.6)
        ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT2, labelpad=2)
        if shade_last:
            ax.axvspan(len(groups) - 1.5, len(groups) - 0.5, color="#f2f2f2", zorder=0)
        style_metric_axis(ax, col, name, better, ideal, all_vals)
    ax = axes.flat[-1]
    ax.axis("off")
    handles = [Patch(color=RF_C, label="Random forest (RF)"), Patch(color=NN_C, label="Neural network (NN)"),
               plt.Line2D([], [], color="#555555", ls=(0, (4, 3)), label="Ideal value")]
    if shade_last:
        handles.append(Patch(color="#f2f2f2", label="All held-out hours\npooled (value shown)"))
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=11)
    if footnote:
        footer(fig, footnote)
    base.save(stem, fig)


def scatter_page(pred, key, order, colours, names, title, subtitle, stem):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", y=1.0)
    fig.text(0.02, 0.935, subtitle, fontsize=10.5, color="#333333")
    lo, hi = 1, 2500
    for ax, model, colour in zip(axes, ["RF", "NN"], [RF_C, NN_C]):
        col = f"{model}_{pred}"
        tested = data[data[col].notna()]
        for g, c, nm in zip(order, colours, names):
            part = tested[tested[key].eq(g)]
            ax.scatter(part["reference"].clip(lo), part[col].clip(lo), s=4, alpha=0.35, color=c, lw=0,
                       rasterized=True, label=f"{nm}  ({len(part):,} h)")
        ax.plot([lo, hi], [lo, hi], color="#191919", lw=1, ls=(0, (4, 3)))
        m = metrics(tested[col], tested["reference"])
        n_low = int((tested[col] < lo).sum())
        ax.set_title(f"{'Random forest' if model == 'RF' else 'Neural network'}   ·   RMSE {m['RMSE']:.1f} µg/m³, "
                     f"R² {m['R2']:.2f}, slope {m['slope']:.2f}", loc="left", fontsize=11, color=colour)
        ax.text(0.98, 0.02, f"{n_low:,} predictions below 1 µg/m³ drawn at 1", transform=ax.transAxes, ha="right",
                fontsize=8, color=TEXT2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(color=GRID, which="major")
        ax.set_xlabel("Reference PM₂.₅ (µg/m³)")
    axes[0].set_ylabel("Held-out prediction (µg/m³)")
    leg = axes[1].legend(loc="upper left", frameon=False, fontsize=8.5, markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    footer(fig, "Log axes so that low and very high concentrations are both visible. Dashed line = perfect agreement; "
                "points below it are under-predictions.")
    base.save(stem, fig)


# ------------------------------------------------------------------------ page 1: date-block diagram
def date_block_diagram():
    example = BLOCKS[1] if len(BLOCKS) > 1 else BLOCKS[0]
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.32 * len(SITE_ORDER) + 4.2), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    fig.suptitle(f"Temporal validation: how the date-block folds work ({LABEL})", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", y=1.0)
    tested_txt = ("Each round tests one block from every site" if len(BLOCKS) > 1 else
                  "The original full-release analysis ran only round 5 (the latest block at every site)")
    fig.text(0.02, 0.965 - 0.25 / (0.32 * len(SITE_ORDER) + 4.2),
             f"Each site's days with data are cut, in date order, into 5 blocks. {tested_txt}; it drops the day "
             f"before and after\nthe test block (gap) and trains on the rest.", fontsize=10.5, color="#333333",
             va="top")
    split_tr, split_te = base.split_masks(data, data["block"], example)
    ypos, heads = site_rows(axes)
    for site in SITE_ORDER:
        at = data["site"].eq(site).to_numpy()
        day_block = data.loc[at].groupby("day")["block"].first()
        n = len(day_block)
        y = ypos[site]
        for start, end, b in runs_of(day_block.to_numpy().tolist()):
            axes[0].add_patch(Rectangle((start / n, y - 0.38), (end - start) / n, 0.76, facecolor=FOLD_C[int(b) - 1],
                                        edgecolor="white", lw=0.6))
        state = []
        for d in day_block.index:
            rows = at & data["day"].eq(d).to_numpy()
            state.append("test" if split_te[rows].any() else "train" if split_tr[rows].any() else "gap")
        style = {"test": FOLD_C[example - 1], "train": "#d9d9d9", "gap": "#333333"}
        for start, end, s in runs_of(state):
            axes[1].add_patch(Rectangle((start / n, y - 0.38), (end - start) / n, 0.76, facecolor=style[s],
                                        edgecolor="white", lw=0.4))
        years = sorted(day_block.index.year.unique())
        span = f"{years[0]}" if len(years) == 1 else f"{years[0]}–{years[-1]}"
        axes[0].text(-0.015, y, f"{site}  ·  {n} d  ·  {span}", ha="right", va="center", fontsize=8.5)
    for ax in axes:
        for r, yh in heads:
            ax.text(0, yh + 0.35, r, fontsize=9.5, fontweight="bold", va="center", color="#333333")
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.spines[["left"]].set_visible(False)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel("Position in the site's days with data (date order)", fontsize=9)
    axes[0].set_title("The 5 blocks at each site", loc="left", pad=8)
    axes[1].set_title(f"Example: round {example} (test block {example})", loc="left", pad=8)
    handles = [Patch(facecolor=FOLD_C[b - 1], label=f"Block {b}") for b in range(1, 6)] + [
        Patch(facecolor="#d9d9d9", label="Train"), Patch(facecolor="#333333", label="Gap: dropped (±1 day)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    footer(fig, "Blocks are cut by days with data, so a block can span a calendar gap. For sites with hundreds of days "
                "the 1-day gaps are too thin to see. '_S' = Barkjohn smoke-study site.")
    fig.texts[-1].set_position((0.01, -0.05))
    base.save("01_Temporal_validation_how_date_blocks_work", fig)


# ----------------------------------------------------------- page 2: smoke by block (heatmap)
def blocks_heatmap():
    peak = data.pivot_table(index="site", columns="block", values="reference", aggfunc="max").reindex(SITE_ORDER)
    fig, ax = plt.subplots(figsize=(10.5, 0.3 * len(SITE_ORDER) + 2.8))
    fig.suptitle("Where the smoke falls: highest reference PM₂.₅ in each date block", x=0.02, ha="left",
                 fontsize=15, fontweight="bold", y=1.0)
    fig.text(0.02, 1 - 0.55 / (0.3 * len(SITE_ORDER) + 2.8),
             "µg/m³ (log colour scale). When a block is tested, its peaks must be predicted by models trained on the "
             "other blocks.", fontsize=10, color="#333333", va="top")
    im = ax.imshow(peak.to_numpy(dtype=float), cmap="Purples", norm=LogNorm(vmin=10, vmax=1600), aspect="auto")
    for i in range(peak.shape[0]):
        for j in range(peak.shape[1]):
            v = peak.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 250 else "#191919")
    ax.set_xticks(range(peak.shape[1]))
    ax.set_xticklabels([f"Block {int(b)}" + ("\n(tested)" if int(b) in BLOCKS and len(BLOCKS) < 5 else "")
                        for b in peak.columns])
    ax.set_yticks(range(len(SITE_ORDER)))
    ax.set_yticklabels([f"{s}  ({site_region[s]})" for s in SITE_ORDER], fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if len(BLOCKS) < 5:
        b = BLOCKS[0] - 1
        ax.add_patch(Rectangle((b - 0.5, -0.5), 1, len(SITE_ORDER), fill=False, edgecolor=FOLD_C[BLOCKS[0] - 1], lw=2.5))
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Highest reference PM₂.₅ (µg/m³)")
    cb.outline.set_visible(False)
    base.save("02_Temporal_validation_blocks_and_smoke_concentrations", fig)


# ------------------------------------------------------------------ page 5: leave-one-region-out diagram
def region_diagram():
    K = len(REGION_NAMES)
    fig, ax = plt.subplots(figsize=(15, 2.6 + 1.05 * len(TESTED) + 1.4))
    fig.suptitle(f"Spatial validation: leave one region out ({LABEL})", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", y=1.0)
    note = "" if len(TESTED) == K else (f" Only rounds {', '.join(map(str, TESTED))} were run; the other regions "
                                        "are always in training.")
    fig.text(0.02, 0.93, "Each round trains on every other region and tests on one whole region the model has never "
             f"seen, so no gap is needed.{note}", fontsize=10.5, color="#333333")
    width = 12.6 / K
    hours = data.groupby("region").size()
    peak = data.groupby("region")["reference"].max()
    rh = data.groupby("region")["RH"].max()
    top = 1.05 * len(TESTED) + 0.4
    ax.set_xlim(0, 15)
    ax.set_ylim(-0.6, top + 2.2)
    ax.axis("off")
    for c, r in enumerate(REGION_NAMES):
        xc = 2.2 + width * (c + 0.5)
        sites = ", ".join(sorted(REGIONS[r]))
        untested = REGION_NAMES.index(r) + 1 not in TESTED
        ax.text(xc, top + 1.75, wrap(r, 22) + ("\n(not tested)" if untested else ""), ha="center", va="center",
                fontsize=10, fontweight="bold", color=TEXT2 if untested else "#191919")
        ax.text(xc, top + 0.95, textwrap.fill(sites, 30), ha="center", va="center", fontsize=7.5, color=TEXT2)
        ax.text(xc, top + 0.3, f"{hours[r]:,} h · max {peak[r]:.0f} µg/m³\nRH up to {rh[r]:.0f}%", ha="center",
                va="center", fontsize=8, color="#333333")
    for i, k in enumerate(TESTED):
        held = REGION_NAMES[k - 1]
        y = top - 0.55 - i * 1.05
        tr = data[~data["region"].eq(held)]
        ax.text(0.05, y + 0.18, f"Round {k}", fontsize=11, fontweight="bold", va="center")
        ax.text(0.05, y - 0.2, f"train {len(tr):,} h (max {tr.reference.max():.0f},\nRH ≤ {tr.RH.max():.0f}%)",
                fontsize=8, va="center", color=TEXT2)
        for c, r in enumerate(REGION_NAMES):
            test = r == held
            ax.add_patch(Rectangle((2.2 + width * c + 0.05, y - 0.4), width - 0.1, 0.8,
                                   facecolor=FOLD_C[k - 1] if test else "#d9d9d9", edgecolor="white", lw=2))
            ax.text(2.2 + width * (c + 0.5), y, "TEST" if test else "train", ha="center", va="center", fontsize=10.5,
                    fontweight="bold", color="white" if test else "#333333")
    base.save("05_Spatial_validation_how_leave_one_region_out_works", fig)


# --------------------------------------------------------------------- page 8: pooled comparison
def comparison_page():
    pooled = table[table.level.eq("pooled (shared hours)")]
    n = int(shared.sum())
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), gridspec_kw={"hspace": 0.62, "wspace": 0.3})
    fig.suptitle(f"New days vs. new places: pooled validation scores ({LABEL}, {n:,} hours tested by both)",
                 x=0.02, ha="left", fontsize=16, fontweight="bold", y=0.995)
    same = ("Both schemes tested every hour." if n == len(data) else
            "Only hours tested by both schemes are compared (date block 5 at sites in the held-out regions), so "
            "the two bars score the same hours.")
    fig.text(0.02, 0.955, "Date blocks test new days at sites the model trained on; leave one region out tests a region "
             f"it never saw. {same}", fontsize=10.5, color="#333333")
    schemes = [(DB, DATE_C), (RG, LOSO_C)]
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
    ax.legend(handles=[Patch(color=DATE_C, label=DB), Patch(color=LOSO_C, label=RG),
                       plt.Line2D([], [], color="#555555", ls=(0, (4, 3)), label="Ideal value")],
              loc="center", frameon=False, fontsize=11)
    base.save("08_Comparison_date_blocks_vs_leave_one_region_out", fig)


# --------------------------------------------------------------------- page 8b: per-site comparison
def per_site_page():
    st = table[table.level.eq("site (shared hours)")]
    groups = [(r, [s for s in sorted(REGIONS[r]) if s in set(st.evaluation)]) for r in REGION_NAMES]
    hours_note = ("n = hours scored at each site" if shared.sum() == len(data) else
                  "n = hours scored at each site (date block 5 only)")
    base.by_site_figure(st, [g for g in groups if g[1]], {s: s for s in SITE_ORDER}, (DB, RG),
                        f"Which sites suffer when their region is unseen? RMSE by site ({LABEL})",
                        f"Same hours under both schemes; {hours_note}. A long line = the model does much worse at that "
                        "site when it has never seen the region.", "08b_Comparison_by_site")


# ------------------------------------------------- pages 7b...: held-out time series, one page per region
LONG_SITE_HOURS = 2500   # longer records are shown as a 45-day window around the site's highest hour
WINDOW_DAYS = 45
MAX_PANELS = 4           # sites per page; bigger regions are split over several pages


def held_out_time_series():
    for k in TESTED:
        region = REGION_NAMES[k - 1]
        sites = sorted(REGIONS[region])
        train_rows = data[~data["region"].eq(region)]
        n_pages = int(np.ceil(len(sites) / MAX_PANELS))
        per_page = int(np.ceil(len(sites) / n_pages))
        for p in range(n_pages):
            chunk = sites[p * per_page:(p + 1) * per_page]
            height = 2.7 * len(chunk) + 1.5
            fig, axes = plt.subplots(len(chunk), 1, figsize=(14, height), squeeze=False,
                                     gridspec_kw={"hspace": 0.6})
            part = f" (part {p + 1} of {n_pages})" if n_pages > 1 else ""
            fig.suptitle(f"Spatial validation: held-out predictions, {region}{part}", x=0.02, ha="left",
                         fontsize=16, fontweight="bold", y=1.0)
            fig.text(0.02, 1 - 0.55 / height,
                     f"Round {k}: every site in this region was predicted by models trained only on the other regions "
                     f"(training reference up to {train_rows.reference.max():.0f} µg/m³, RH up to "
                     f"{train_rows.RH.max():.0f}%).", fontsize=10.5, color="#333333", va="top")
            for ax, site in zip(axes[:, 0], chunk):
                rows = data[data["site"].eq(site)].sort_values("time").reset_index(drop=True)
                rf_rmse = np.sqrt(np.mean((rows.RF_reg - rows.reference) ** 2))
                nn_rmse = np.sqrt(np.mean((rows.NN_reg - rows.reference) ** 2))
                n_days = rows["day"].nunique()
                note = ""
                if len(rows) > LONG_SITE_HOURS:
                    peak = rows.loc[rows["reference"].idxmax(), "time"]
                    half = pd.Timedelta(days=WINDOW_DAYS / 2)
                    rows = rows[(rows.time >= peak - half) & (rows.time <= peak + half)].reset_index(drop=True)
                    note = f"   ·   showing {WINDOW_DAYS} days around the peak (of {n_days} days; RMSE uses all)"
                x, jumps = base.hour_axis(ax, rows)
                base.broken_line(ax, x, rows["reference"], jumps, color=base.REF_C, lw=1.6, label="Reference monitor")
                base.broken_line(ax, x, rows["RF_reg"], jumps, color=RF_C, lw=1.0, label="RF (region held out)")
                base.broken_line(ax, x, rows["NN_reg"], jumps, color=NN_C, lw=1.0, alpha=0.9,
                                 label="NN (region held out)")
                years = sorted(rows["time"].dt.year.unique())
                span = f"{years[0]}" if len(years) == 1 else f"{years[0]}–{years[-1]}"
                ax.set_title(f"{site} ({span})   ·   RMSE: RF {rf_rmse:.1f}, NN {nn_rmse:.1f} µg/m³{note}",
                             loc="left", fontsize=10.5)
                ax.set_ylabel("PM₂.₅ (µg/m³)")
                ax.grid(axis="y", color=GRID)
            fig.legend(handles=[plt.Line2D([], [], color=base.REF_C, lw=2, label="Reference monitor"),
                                plt.Line2D([], [], color=RF_C, lw=2, label="RF (region held out)"),
                                plt.Line2D([], [], color=NN_C, lw=2, label="NN (region held out)")],
                       loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04 * 9 / height))
            footer(fig, "x-axis = hours with data in time order; dashed vertical lines mark calendar gaps "
                        "(more than 6 hours without data).")
            fig.texts[-1].set_position((0.01, -0.075 * 9 / height))
            slug = "".join(ch if ch.isalnum() else "_" for ch in region).strip("_")
            base.save(f"07b_Spatial_held_out_time_series_{k}{chr(96 + p + 1) if n_pages > 1 else ''}_{slug}", fig)


# ------------------------------------------------------------------------------------------ build
base.equations_page_accuracy()
base.equations_page_agreement()
date_block_diagram()
blocks_heatmap()
block_groups = [(f"{b}", temporal[("RF", f"Block {b}")], temporal[("NN", f"Block {b}")]) for b in BLOCKS]
if len(BLOCKS) > 1:
    block_groups.append(("All", temporal[("RF", "All")], temporal[("NN", "All")]))
metric_grid(block_groups, f"Temporal validation results by date block ({LABEL})",
            ("Each block tested by models trained on the other blocks. 'All' = every held-out hour pooled."
             if len(BLOCKS) > 1 else
             f"Only block 5 was validated in the original analysis ({int(db_has.sum()):,} hours across all sites)."),
            "03_Temporal_validation_results_by_block", "Test block", shade_last=len(BLOCKS) > 1)
scatter_page("db", "block", BLOCKS, [FOLD_C[b - 1] for b in BLOCKS], [f"Block {b}" for b in BLOCKS],
             "Temporal validation: held-out predictions vs. reference",
             "Every prediction was made by a model that never trained on that block (colour = test block).",
             "04_Temporal_validation_held_out_predictions")
region_diagram()
region_groups = [(SHORT.get(REGION_NAMES[k - 1], REGION_NAMES[k - 1]), spatial[("RF", REGION_NAMES[k - 1])],
                  spatial[("NN", REGION_NAMES[k - 1])]) for k in TESTED]
region_groups.append(("All", spatial[("RF", "All")], spatial[("NN", "All")]))
metric_grid(region_groups, f"Spatial validation results by held-out region ({LABEL})",
            "Each region tested by models trained only on the other regions. 'All' = every held-out hour pooled.",
            "06_Spatial_validation_results_by_held_out_region", "Held-out region")
scatter_page("reg", "region", [REGION_NAMES[k - 1] for k in TESTED], [FOLD_C[k - 1] for k in TESTED],
             [REGION_NAMES[k - 1] for k in TESTED],
             "Spatial validation: held-out predictions vs. reference",
             "Each region predicted by models trained only on the other regions (colour = held-out region).",
             "07_Spatial_validation_held_out_predictions")
held_out_time_series()
comparison_page()
per_site_page()

pdf_path = OUT / f"Validation and Method Agreement Report ({LABEL}).pdf"
with PdfPages(pdf_path) as pdf:
    for stem, fig in base.pages:
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
        plt.close(fig)
print("Wrote", pdf_path)
show = table[table.level.isin(["block", "region", "pooled", "pooled (shared hours)"])]
print(show[["validation", "level", "evaluation", "model", "n", "RMSE", "R2", "MBE", "slope"]].round(3).to_string(index=False))
