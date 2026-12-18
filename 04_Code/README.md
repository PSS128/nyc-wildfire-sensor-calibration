# Code

Run from the project root, in folder order. See the main README for the full pipeline.

- `1_Data_Preparation/`: EPA station extracts, Barkjohn training sets, the NYC hourly table.
- `2_Published_Corrections/`: Hojeily hybrid, Holder and Barkjohn corrections for F1/F2, and the method-236 sensitivity.
- `3_RF_NN_Models/`: `RF_NN_Barkjohn_Calibration.ipynb` (all six RF/NN models) and `Training/` (the scripts that trained the saved 15-site and full-release models).
- `4_Validation/`: runs of the notebook with the paper's settings, the full-release date-block validation, and the validation reports.

`project_paths.py` and `project_catalog.json` map the logical paths used by the scripts in folders 1–2 to their locations in this layout.
