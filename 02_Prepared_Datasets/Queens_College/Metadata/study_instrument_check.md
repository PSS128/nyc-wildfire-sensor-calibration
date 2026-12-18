# Study instrument and POC check

The [Zenodo Reference/Regulatory Instrument Data section](https://zenodo.org/records/16989885) identifies site 36-081-0124 and parameter codes 88101, 44201, and 42602. The [study supporting information](https://ndownloader.figshare.com/files/60624567), **PDF page 2, Table S1** (printed page 1), identifies the following reference instruments. The publisher's Figshare record is [30951270](https://api.figshare.com/v2/articles/30951270); the downloaded PDF's MD5 matches the publisher's `88637b0b7343064c9cfb1fc38326ff8b`.

| Compound | Study reference instrument | Observed hourly POC / method | Assessment |
| --- | --- | --- | --- |
| PM2.5, 88101 | Teledyne API T640 | POC 4 / 236; POC 24 / 736; POC 4 / 636 | All describe the T640, but original, corrected, and aligned data versions must be distinguished. |
| O3, 44201 | Teledyne API T400 ozone analyzer | POC 1 / 087, ultraviolet absorption | The sole hourly ozone stream is consistent with the study's measurement principle. Code 087 does not uniquely establish the model number. |
| NO2, 42602 | Thermo Electron 42C-TL, 42i-TL | POC 1 / 574, chemiluminescence | The hourly method description matches the study's model family. |

Table S1 does **not** specify POCs or which PM2.5 processing version was used. AQS POCs identify measurement streams and do not necessarily represent independent physical instruments: the original and corrected T640 streams overlap exactly here. The current monitor-description file also includes PM2.5 POC 1, a gravimetric sampler; **it contributes no measurements to the downloaded hourly files**. It was not substituted for the continuous T640.

## PM2.5 selection

The [EPA advisory](https://aqs.epa.gov/aqsweb/airdata/Data_Advisory_PM25_88101_Pregen_Files.pdf) recommends the corrected/aligned T640 method codes 736 and 636 over original method 236. The `PM25_Recommended_736_636` files follow that recommendation:

| Stream | First and last observed GMT timestamps in the requested period | Rows | Use in EPA-preferred file |
| --- | --- | ---: | --- |
| POC 4 / method 236, original T640 | 2023-05-02 00:00 to 2023-07-14 04:00 | 1,754 | Excluded from this view; retained in complete extract |
| POC 24 / method 736, corrected T640 | 2023-05-02 00:00 to 2023-07-14 04:00 | 1,754 | Retained |
| POC 4 / method 636, T640 with Network Data Alignment | 2023-07-14 05:00 to 2024-08-31 23:00 | 9,848 | Retained |

The selected streams have no overlapping GMT timestamps and preserve all 11,602 available PM2.5 hours. This is a row selection and chronological concatenation, with no averaging or recalculation. June contains 720 corrected POC 24 / method 736 rows. Original POC 4 / method 236 also has 720 June rows and is preserved in the complete extract for comparison.

The latest AQS monitor metadata lists `All (2021-01-01 - 2023-07-13)` under Exclusions for PM2.5 POC 4. That metadata is retained in `station_monitor_descriptions.csv`; the extraction does not interpret it as a direction to remove the wildfire observations. The separate EPA-preferred view follows the advisory's method-based recommendation.

The study reports a reference PM2.5 maximum of 411.1 micrograms/m3 in Table S1. The currently downloaded hourly data in the requested interval peak at **412** in original method 236 and **410.1** in corrected method 736. Thus, the current download does not establish exact numerical equivalence with the study's historical reference extraction. All requested data and both versions have been retained; exact replication would require the authors' original reference extraction or an explicit POC/method/version rule.

## Before a later merge

Use UTC timestamps from Date GMT and Time GMT. Use the EPA-preferred PM2.5 view for a current EPA-recommended series, or choose a documented PM2.5 version when reproducing the study. Keep the source POC and Method Code through the merge. O3 and NO2 each have one hourly POC and method in this extraction. Verify timestamp uniqueness and use a one-to-one join; preserve missing hours as missing. O3's EPA ppm values need conversion to ppb for comparison with the study. No sensor/reference merge has been performed here.
