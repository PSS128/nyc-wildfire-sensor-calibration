# nyc-wildfire-sensor-calibration

Code and prepared data for evaluating corrections of a low-cost PM2.5 sensor during the June 2023 Canadian wildfire smoke in New York City.

The sensor is the AQA2020 package (Plantower PMS5003) of the New York City air quality mesonet (Hojeily et al., 2026). It is compared with two references: the Queens College Teledyne T640 (EPA method 736, colocated) and the Elizabeth Lab, NJ, Thermo 5014i beta attenuation monitor (method 183, about 34 km away). There are two smoke events:

| Event | NYC dates | Hours |
|---|---|---|
| F1 | June 6–9, 2023 | 96 |
| F2 | June 28–30, 2023 | 72 |

Ten outputs are compared: raw ATM, three published corrections (Hojeily et al. hybrid MLR/RF, Holder et al. 2020 smoke CF1 + T, Barkjohn et al. 2022) and six machine-learning corrections. The six are a random forest (RF) and a neural network (NN) trained on each of three subsets of the Barkjohn et al. (2022) PurpleAir smoke dataset:

| Training set | Hours | Sites |
|---|---|---|
| 3 sites (Atascadero, Missoula, Pinehurst smoke periods) | 1,569 | 3 |
| 15 sites (all Table 2 smoke-study periods) | 18,082 | 15 |
| Full release | 126,148 | 27 location labels |

## Repository layout

```
01_Source_Data/         downloaded source files (not in the repository; see "Data" below)
02_Prepared_Datasets/   station extracts, Barkjohn training sets, the 168 NYC smoke hours
03_Results/             trained models, validation outputs, published-correction results
04_Code/
  1_Data_Preparation/     EPA station extracts, Barkjohn training sets, NYC hourly table
  2_Published_Corrections/  Hojeily, Holder and Barkjohn corrections applied to F1/F2
  3_RF_NN_Models/         RF_NN_Barkjohn_Calibration.ipynb + 15-site / full-release training scripts
  4_Validation/           notebook runs used in the paper, held-out combinations, validation reports
```

## Pipeline

Run each step from the project root. The step numbers match the `04_Code` folders.

1. **Prepare data** (`04_Code/1_Data_Preparation`)
   - `Queens_Reference/build_dataset.py`, `build_wildfire_windows.py`: Queens College reference data. These download the EPA AQS hourly files if they are missing.
   - `Elizabeth_BAM/extract_epa_station.py`, `build_dataset.py`, `validate_dataset.py`: Elizabeth Lab BAM.
   - `Reference_Instruments/build_reference_comparison.py`: daily T640, BAM and FRM values.
   - `Barkjohn_and_NYC/build_barkjohn_datasets.py`: the 3-site, 15-site and full-release training sets, with five date-block folds per site.
2. **Published corrections** (`04_Code/2_Published_Corrections`)
   - `Hojeily_Hybrid/apply_hojeily.py`: needs scikit-learn 1.0.2 (see Environments).
   - `Holder_and_Barkjohn/analyze_purpleair.py`, `analyze_barkjohn.py`, `analyze_ambient_calibrations.py`: Holder and Barkjohn corrections, plus Appendix A.
   - `Queens_236_Sensitivity/analyze_method_236.py`: scores against the original T640 record (method 236).
   - Then `1_Data_Preparation/Barkjohn_and_NYC/build_nyc_hourly_inputs.py` combines everything into `02_Prepared_Datasets/NYC_Wildfire_Hours/NYC_wildfire_hours.csv`.
3. **RF and NN** (`04_Code/3_RF_NN_Models`)
   - `RF_NN_Barkjohn_Calibration.ipynb` trains or loads the six models, validates them and applies them to the 168 NYC hours. Its settings cell documents every option.
   - `Training/train_all_smoke_rf_parallel.py`, `train_all_smoke_nn.py` and `train_full_release_calibrations.py` produced the saved 15-site and full-release models in `03_Results/Trained_Models`.
4. **Validation** (`04_Code/4_Validation`)
   - `Notebook_Runs/run_notebook_settings.py <run>` reruns the notebook with the settings of each run in the paper: `baseline`, `leave_one_site_out`, `regions_15_sites`, `regions_full_release`.
   - `run_date_blocks_full_release.py` and `combine_full_release_blocks.py` produce the full-release temporal validation.
   - `Validation_Reports/plot_validation_report.py` and `plot_regional_validation_large.py {15_sites|full_release}` write the reports in `03_Results/Validation_Reports`. The 3-site report includes agreement among the nine corrections at NYC.

Both the notebook and `run_notebook_settings.py` check their NYC predictions and pooled metrics against the saved baseline run in `03_Results/RF_NN_Notebook_Outputs/baseline`. With the default settings, the differences are below 1e-13 µg/m³.

## Data

Download these into `01_Source_Data/` before running steps 1–2:

| Source | Where it goes |
|---|---|
| EPA AQS pre-generated hourly files (`hourly_88101_2023.zip`, `hourly_88101_2024.zip`, `hourly_44201_*`, `hourly_42602_*`, `aqs_monitors.zip`): https://aqs.epa.gov/aqsweb/airdata/download_files.html | `EPA_National_Archives/Hourly_2023_2024/` |
| Barkjohn et al. (2022) PurpleAir smoke dataset (`Finaldataset_correcteddatasetwholding_10_26_22.csv`): https://doi.org/10.23719/1528138 | `Barkjohn_Original_Files/` |
| Hojeily et al. (2026) AQA2020 data and frozen v1.3 models: https://zenodo.org/records/16989885; supporting information: https://doi.org/10.1021/acsestair.5c00205 | `Hojeily_Original_Files/` and `Published_Papers_and_Models/Hojeily_Published_Models/` |
| Holder et al. (2020) smoke correction coefficients (supplement, Table S3): https://doi.org/10.3390/s20174796 | `Published_Papers_and_Models/Holder/` |

The prepared datasets in `02_Prepared_Datasets` are already in the repository. Steps 3–4 run from these without the raw downloads.

## Environments

- Main: Python 3.12; see `requirements.txt`.
- Legacy: Python 3.10 with scikit-learn 1.0.2 (`requirements-sklearn-1.0.2.txt`). Two steps need it:
  - the Hojeily RF models;
  - predicting with the saved full-release RF.

  The notebook looks for this interpreter at `04_Code/Environments/hojeily_py310/Scripts/python.exe` (variable `OLD_SKLEARN_PYTHON`).

## Model files

The three random forests used in the paper are stored with [Git LFS](https://git-lfs.com) (run `git lfs install` before cloning):

- 3 sites: `03_Results/RF_NN_Notebook_Outputs/baseline/models/RF_3_sites.joblib`
- 15 sites: `03_Results/Trained_Models/15_Sites/RF/RF_All_smoke_Full_data_refit.joblib`
- full release: `03_Results/Trained_Models/Full_Release/RF/RF_full_release.joblib`

NN weights are included as portable JSON. Raw downloads (`01_Source_Data`), cross-validation fold models and PyTorch checkpoints (`*.pt`) are not included.

## References

- Barkjohn, K. K., Holder, A. L., Frederick, S. G., & Clements, A. L. (2022). Correction and accuracy of PurpleAir PM2.5 measurements for extreme wildfire smoke. *Sensors*, 22(24), 9669. https://doi.org/10.3390/s22249669
- Holder, A. L., Mebust, A. K., Maghran, L. A., McGown, M. R., Stewart, K. E., Vallano, D. M., Elleman, R. A., & Baker, K. R. (2020). Field evaluation of low-cost particulate matter sensors for measuring wildfire smoke. *Sensors*, 20(17), 4796. https://doi.org/10.3390/s20174796
- Hojeily, E. H., Covert, J. M., Schwab, M. J., Moore, C., Lu, C.-H., Bari, M. A., & Miller, S. D. (2026). A network calibration approach improves the accuracy and long-term stability of a low-cost air quality mesonet in New York City. *ACS ES&T Air*, 3(1), 58–72. https://doi.org/10.1021/acsestair.5c00205
