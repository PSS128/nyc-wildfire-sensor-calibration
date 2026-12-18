# Elizabeth Lab BAM reference

EPA station **34-039-0004**, parameter **88101**, **POC 3 / method 183**, continuous beta attenuation. The Method Name identifies the Thermo Scientific 5014i or FH62C14-DHS family; NJDEP identifies the 5014i at this site. Daily method 145 is excluded.

- `Study_Period`: 9,410 observed readings from May 2, 2023 through August 31, 2024 UTC. The GMT file is a minimal timestamp/measurement view of the same observations.
- `Exact_Hojeily_Timestamp_Range`: covers May 1, 2023 00:00 UTC through September 1, 2024 00:00 UTC inclusive. The observed file has 9,434 rows. The aligned hourly grid has 11,737 rows, preserving missing BAM observations as blank values.
- `Wildfire_2023`: separate F1 June 6–9 and F2 June 28–30 NYC reference extracts; 96 and 72 complete hours.
- `Instrument_Selection`: all-method station extract and documentation, retained to audit instrument choice.
- `Metadata`: monthly availability, missing hours, extraction audit, instrument/POC checks, and provenance.

The station switches from method 183 to 209 after July 1, 2024 04:00 UTC. Method 209 was not substituted into the 183 dataset. Negative readings and RF wildfire qualifiers remain unchanged.

Sensor joins are in `../NYC_Wildfire_Hours/Per_Correction/Elizabeth_BAM`. Results comparing the same predictions against this distant station are in `03_Results/Wildfire_2023/Elizabeth_183_Cross_Site`. Those differences include spatial variability and cannot isolate sensor calibration error.

Contents:

- [Exact_Hojeily_Timestamp_Range/](<Exact_Hojeily_Timestamp_Range>)
- [Instrument_Selection/](<Instrument_Selection>)
- [Metadata/](<Metadata>)
- [Study_Period/](<Study_Period>)
- [Wildfire_2023/](<Wildfire_2023>)
