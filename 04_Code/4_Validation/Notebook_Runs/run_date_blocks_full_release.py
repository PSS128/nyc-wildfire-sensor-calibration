"""Temporal validation of the full-release RF and NN on date blocks 1-4 (block 5 was validated originally).

Runs the functions and settings in RF_NN_Barkjohn_Calibration.ipynb unchanged, one block and model at a time, and
saves after each one. Run it again after an interruption and it continues with whatever is missing.
Validation only: the final models and the NYC predictions are not touched.
Then run combine_full_release_blocks.py to merge blocks 1-4 with block 5.
"""
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "03_Results/RF_NN_Notebook_Outputs/date_blocks_full_release"   # output folder
BLOCKS = [1, 2, 3, 4]
os.chdir(ROOT)

nb = json.loads((ROOT / "04_Code/3_RF_NN_Models/RF_NN_Barkjohn_Calibration.ipynb")
                .read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][:7]   # settings ... metrics
changes = {'RUN_NAME = "baseline"': f'RUN_NAME = "{HERE.name}"',
           'TRAINING_SETS = ["3_sites", "15_sites", "full_release"]': 'TRAINING_SETS = ["full_release"]'}
for old, new in changes.items():
    assert cells[0].count(old) == 1, old
    cells[0] = cells[0].replace(old, new)
ns = {"__name__": "notebook"}
for source in cells:
    exec(compile(source, "notebook", "exec"), ns)
assert ns["FOLD_SCHEME"] == "date_blocks" and ns["N_FOLDS"] == 5 and ns["EMBARGO_DAYS"] == 1
pd, np = ns["pd"], ns["np"]
df, folds = ns["training"]["full_release"], ns["fold_ids"]["full_release"]
saved = pd.read_csv(ns["SAVED_FOLDS"]["full_release"], usecols=["CV_fold"])["CV_fold"].to_numpy()
assert np.array_equal(saved, folds.to_numpy())   # same blocks as the original analysis

for block in BLOCKS:
    train, test = ns["split_fold"](df, folds, block)
    for model in ["RF", "NN"]:
        path = HERE / f"block_{block}_{model}.csv"
        if path.exists():
            print(f"block {block} {model}: already done", flush=True)
            continue
        started = time.time()
        if model == "RF":
            p = ns["predict_rf"](ns["fit_rf"](df.loc[train], ns["RF_ROWS_PER_TREE"]["full_release"]), df.loc[test])
        else:
            p = ns["predict_nn"](ns["fit_nn"](df.loc[train]), df.loc[test])
        assert np.isfinite(p).all() and len(p) == test.sum()
        out = df.loc[test, ["site", "hr", "reference"]].assign(block=block, prediction=p)
        out.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(f"block {block} {model}: RMSE {ns['metrics'](p, out['reference'])['RMSE']:.2f}  train {train.sum():,}  "
              f"test {test.sum():,}  ({time.time() - started:.0f} s)", flush=True)
(HERE / "run_settings.json").write_text(json.dumps(dict(
    training_set="full_release", fold_scheme="date_blocks", blocks_run=BLOCKS, n_folds=5, embargo_days=1,
    RF_settings=ns["RF_SETTINGS"], RF_rows_per_tree=6000, NN_settings=ns["NN_SETTINGS"]), indent=1), encoding="utf-8")
print("ALL DONE", flush=True)
