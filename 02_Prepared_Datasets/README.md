# Prepared datasets

Written by `04_Code/1_Data_Preparation` and `04_Code/2_Published_Corrections`. Original EPA fields, qualifiers and missing hours are kept; no POCs were averaged.

| Folder | Contents |
|---|---|
| `Barkjohn_3_Sites/` | 1,569 smoke hours at Atascadero, Missoula (prescribed smoke) and Pinehurst, with date-block folds |
| `Barkjohn_15_Sites/` | 18,082 hours from the 15 smoke-study periods in Barkjohn et al. (2022), Table 2, with folds and a site summary |
| `Barkjohn_Full_Release/` | all 126,148 hourly pairs of the release (27 location labels), folds and flags for the 3-site and 15-site subsets |
| `NYC_Wildfire_Hours/` | the 168 F1/F2 hours: AQA2020 inputs, references and published corrections |
| `Queens_College/` | EPA AQS extracts for station 36-081-0124 (T640 methods 736 and 236, other POCs, O3, NO2) |
| `Elizabeth_Lab_BAM_183/` | EPA AQS extracts for station 34-039-0004 (method 183, POC 3), about 34 km away |
| `Teledyne_BAM_FRM/` | daily T640, BAM and FRM values for the reference-instrument comparison |

In the Barkjohn files, each site-hour appears once (the release repeats it 12 times with identical values). Timestamps are as stored in the release, whose timezone is undocumented.
