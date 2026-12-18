"""Run RF_NN_Barkjohn_Calibration.ipynb with the settings of one of the runs reported in the paper.

    python run_notebook_settings.py baseline              3-site date blocks; NYC predictions of all six models
    python run_notebook_settings.py leave_one_site_out    3-site spatial validation
    python run_notebook_settings.py regions_15_sites      15-site leave-one-region-out validation
    python run_notebook_settings.py regions_full_release  full-release leave-one-region-out (regions 1-3)

Optional second argument: a different output folder name (e.g. to test a rerun without replacing the saved run).
The notebook's code cells run unchanged except for the settings cell. Outputs go to
03_Results/RF_NN_Notebook_Outputs/<run name>/. The temporal validation of the full release is in
run_date_blocks_full_release.py.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / "04_Code/3_RF_NN_Models/RF_NN_Barkjohn_Calibration.ipynb"

DEFAULTS = {
    'RUN_NAME = "baseline"': None,
    'TRAINING_SETS = ["3_sites", "15_sites", "full_release"]': None,
    'VALIDATE = {"3_sites": True, "15_sites": False, "full_release": False}': None,
    'FOLD_SCHEME = "date_blocks"': None,
    '"full_release": [5]}': None,
}
RUNS = {
    "baseline": {},
    "leave_one_site_out": {
        'TRAINING_SETS = ["3_sites", "15_sites", "full_release"]': 'TRAINING_SETS = ["3_sites"]',
        'FOLD_SCHEME = "date_blocks"': 'FOLD_SCHEME = "regions"'},
    "regions_15_sites": {
        'TRAINING_SETS = ["3_sites", "15_sites", "full_release"]': 'TRAINING_SETS = ["15_sites"]',
        'VALIDATE = {"3_sites": True, "15_sites": False, "full_release": False}':
            'VALIDATE = {"3_sites": False, "15_sites": True, "full_release": False}',
        'FOLD_SCHEME = "date_blocks"': 'FOLD_SCHEME = "regions"'},
    "regions_full_release": {
        'TRAINING_SETS = ["3_sites", "15_sites", "full_release"]': 'TRAINING_SETS = ["full_release"]',
        'VALIDATE = {"3_sites": True, "15_sites": False, "full_release": False}':
            'VALIDATE = {"3_sites": False, "15_sites": False, "full_release": True}',
        'FOLD_SCHEME = "date_blocks"': 'FOLD_SCHEME = "regions"',
        '"full_release": [5]}': '"full_release": [1, 2, 3]}'},
}


def main():
    run = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) > 2 else run
    changes = dict(RUNS[run])
    changes['RUN_NAME = "baseline"'] = f'RUN_NAME = "{folder}"'
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for old, new in changes.items():
        assert old in DEFAULTS and cells[0].count(old) == 1, old
        cells[0] = cells[0].replace(old, new)
    os.chdir(ROOT)
    ns = {"__name__": "notebook"}
    for i, source in enumerate(cells, start=1):
        print(f"--- code cell {i}", flush=True)
        exec(compile(source, f"notebook cell {i}", "exec"), ns)


if __name__ == "__main__":
    main()
