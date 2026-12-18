TELEDYNE, BAM AND GRAVIMETRIC FRM: DAILY REFERENCE COMPARISON

The graph shows June 2023 and shades the NYC F1 (June 6-9) and F2 (June 28-30)
wildfire windows. Three measured reference series are shown on one time axis.
No PurpleAir readings, calibration predictions or fitted models are included.

INSTRUMENTS AND LOCATIONS
Teledyne: Queens College, 36-081-0124. June uses corrected T640, POC24/method736.
The full study dataset follows the existing EPA-preferred sequential series:
POC24/method736, then POC4/method636 after July 14, 2023. UTC hours are unique;
different POCs are not averaged together at one hour. Days containing a stream
transition retain both method and POC identifiers in the daily metadata.
BAM: Elizabeth Lab, NJ, 34-039-0004, POC3/method183, Thermo 5014i-family beta
attenuation. This station differs geographically from Queens, so differences
include spatial variation and cannot isolate instrument bias.
FRM: supplied queens_college_frm_data_only.txt, dataset EPAPM25MFRMD, Queens
360810124/POC1. Original MF_Val values are retained. AuxID=7 is an identifier,
not an inferred method code. The supplied file has no explicit unit, method,
sample-duration or start/stop fields. Values are interpreted as PM2.5 ug/m3
from the user's FRM dataset description. Current AQS monitor metadata identifies
POC1's last method as 145, R&P Model2025 sequential gravimetric sampling; that
current description does not verify the method used for each historical sample.

TIME AND AVERAGING
1. Check each hourly file for unique UTC timestamps and the requested station,
parameter, POC/method and units. Verify that source Date Local/Time Local equals
UTC minus five hours throughout both hourly files.
2. Compute unweighted means of observed hourly values by the source AQS Date
Local. These are fixed local-standard (UTC-5) days, not civil NYC daylight-time
days. EPA documents local-standard midnight-to-midnight daily summaries:
https://aqs.epa.gov/aqsweb/airdata/FileFormats.html
3. Require at least 18 of 24 hourly observations to publish an analysis daily
mean. This is this comparison's coverage rule, not a claim that the result is
an official EPA daily regulatory summary. Store both hourly counts and the mean
of all available hours, including lower-coverage days, in separate columns.
The approved daily field and graph remain blank where fewer than 18 hours exist.
4. Join each supplied FRM value to its reported date, assuming that it represents
the same AQS local-standard 24-hour day. The file does not provide the sampler's
actual start/stop times, so this alignment is provisional rather than independently
verified. Explicit UTC and NYC daily interval columns make the assumption visible.
5. Do not repeat an FRM result across 24 hourly rows, fill missing samples or draw
a line interpolating FRM over unobserved days. Plot only actual supplied FRM points.
6. Shade the original NYC wildfire windows after converting their exact endpoints
to the plot's local-standard basis. Each daily row also records exact hours of
overlap with each NYC window. In June a local-standard day runs 01:00-01:00 NYC.
7. Preserve source negative values and informational wildfire qualifiers. Do not
clip, interpolate, calibrate or remove flagged wildfire observations.

WHAT IS AVAILABLE
The source FRM file has June wildfire-window readings on June 6 (58.66 ug/m3)
and June 29 (26.83 ug/m3). It has no supplied reading on June 7-9, June 28 or
June 30. The June 7 optical-monitor peak therefore has no concurrent supplied
FRM sample. Eight June dates have all three usable daily values; only two are
inside the requested wildfire windows. No small-sample accuracy ranking or R2
claim is made. Reported difference columns are arithmetic comparisons, not proof
of calibration error, given the FRM timing assumption and the BAM's location.

The complete daily calendar covers May 2, 2023-August 31, 2024 (the study period).
FRM samples after August 2024 remain intact in the original source but are outside
this comparison. BAM method183 ends July 1, 2024 04:00 UTC; method209 is not silently
substituted. Missing daily BAM values remain blank after the method183 series ends.

SOURCE DOCUMENTATION
EPA hourly archive: https://aqs.epa.gov/aqsweb/airdata/hourly_88101_2023.zip
EPA format and time conventions: https://aqs.epa.gov/aqsweb/airdata/FileFormats.html
Source files, hashes, exact observed streams and output counts are recorded in
provenance_and_validation.json. The original FRM text and hourly CSVs are unchanged.

COUNTS
{
  "full_study_daily_rows": 488,
  "June_daily_rows": 30,
  "June_Teledyne_daily_values": 30,
  "June_BAM_daily_values": 23,
  "June_FRM_values": 10,
  "June_all_three_matched_days": 8,
  "wildfire_all_three_matched_days": 2,
  "supplied_FRM_total_rows": 201,
  "supplied_FRM_rows_in_study": 161
}
