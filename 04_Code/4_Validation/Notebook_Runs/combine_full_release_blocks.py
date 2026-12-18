"""Combine the full-release temporal validation: date blocks 1-4 (run_date_blocks_full_release.py) and block 5
(train_full_release_calibrations.py --fold 5) into one held-out prediction per hour, plus metrics.

    python combine_full_release_blocks.py [output_folder]

Writes temporal_held_out_predictions_blocks_1_to_5.csv and temporal_validation_metrics_blocks_1_to_5.csv to
03_Results/RF_NN_Notebook_Outputs/date_blocks_full_release/ (or output_folder).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "03_Results/RF_NN_Notebook_Outputs/date_blocks_full_release"
BLOCK_5 = ROOT / "03_Results/Trained_Models/Full_Release"
DATA = ROOT / "02_Prepared_Datasets/Barkjohn_Full_Release/Barkjohn_full_release_hourly.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else RUN


def metrics(x, model):
    e, y = x[model] - x.reference, x.reference
    return dict(n=len(x), RMSE=np.sqrt((e ** 2).mean()), MBE=e.mean(), MAE=e.abs().mean(),
                R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                slope=np.polyfit(y, x[model], 1)[0] if len(x) > 1 else np.nan)


def main():
    hours = pd.read_csv(DATA).rename(columns={"city": "site", "EPA reference": "reference", "CV_fold": "block"})
    hours = hours[["site", "hr", "CF1", "RH", "reference", "block"]]
    for model in ("RF", "NN"):
        parts = [pd.read_csv(RUN / f"block_{b}_{model}.csv") for b in range(1, 5)]
        parts.append(pd.read_csv(BLOCK_5 / f"{model}/fold_5_predictions.csv").rename(columns={"city": "site"}))
        held_out = pd.concat(parts)[["site", "hr", "prediction"]].rename(columns={"prediction": model})
        hours = hours.merge(held_out, on=["site", "hr"], how="left", validate="one_to_one")
    assert len(hours) == 126148 and hours[["RF", "NN"]].notna().all().all()
    for b in range(1, 5):   # each block file holds exactly that block's hours
        block = pd.read_csv(RUN / f"block_{b}_RF.csv").merge(hours, on=["site", "hr"])
        assert len(block) == (hours.block == b).sum() and (block.block_y == b).all()
        assert np.allclose(block.reference_x, block.reference_y)

    rows = []

    def add(table, group, x):
        for model in ("RF", "NN"):
            rows.append(dict(table=table, group=group, model=model, sites=x.site.nunique(),
                             reference_mean=x.reference.mean(), reference_max=x.reference.max(), **metrics(x, model)))

    for b in range(1, 6):
        add("block", f"Block {b}", hours[hours.block == b])
    add("block", "All 5 blocks", hours)
    add("block", "Blocks 1-4", hours[hours.block < 5])
    for label, low, high in (("Under 35", -9e9, 35), ("35-125", 35, 125), ("125-225", 125, 225), ("225 and over", 225, 9e9)):
        add("range all blocks", label, hours[(hours.reference >= low) & (hours.reference < high)])
    for b in range(1, 6):
        x = hours[hours.block == b]
        add("over 40", f"Block {b} >40", x[x.reference > 40])
        add("under 40", f"Block {b} <=40", x[x.reference <= 40])
        add("225+", f"Block {b} 225+", x[x.reference >= 225])
    add("over 40", "All >40", hours[hours.reference > 40])
    add("under 40", "All <=40", hours[hours.reference <= 40])
    for site, x in hours.groupby("site"):
        add("site", site, x)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "temporal_validation_metrics_blocks_1_to_5.csv", index=False)
    hours.to_csv(OUT / "temporal_held_out_predictions_blocks_1_to_5.csv", index=False)
    print(f"Wrote {len(hours):,} held-out hours and {len(rows)} metric rows to {OUT}")


if __name__ == "__main__":
    main()
