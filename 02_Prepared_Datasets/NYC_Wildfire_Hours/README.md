# NYC wildfire hours

`NYC_wildfire_hours.csv`: one row per hour for F1 (June 6–9, 2023, 96 h) and F2 (June 28–30, 2023, 72 h), built by `04_Code/1_Data_Preparation/Barkjohn_and_NYC/build_nyc_hourly_inputs.py`.

| Column | Meaning |
|---|---|
| `Raw CF1`, `Raw ATM` | AQA2020 Plantower PM2.5 outputs, µg/m³ |
| `Ambient T (C)`, `Ambient RH (%)` | AQA2020 ambient temperature and humidity |
| `Queens College (736)` | Teledyne T640, corrected record (method 736) |
| `Queens College original (236)` | Teledyne T640, original record (method 236) |
| `Elizabeth BAM (183)` | Thermo 5014i BAM, Elizabeth Lab, NJ |
| `Hojeily hybrid`, `Holder smoke CF1 + T`, `Barkjohn 2022` | published corrections |

`Per_Correction/` holds the hourly outputs of each published-correction script, which the table is built from. The RF and NN predictions are in `03_Results/RF_NN_Notebook_Outputs/baseline/NYC_hourly_predictions.csv`.
