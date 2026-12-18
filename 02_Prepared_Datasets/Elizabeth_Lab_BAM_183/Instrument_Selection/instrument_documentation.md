Elizabeth Lab is AQS site **34-039-0004**, at the NJ Turnpike Interchange 13 Toll
Plaza in Union County, NJ. The NJDEP 2022 network plan identifies a Thermo 5014i
continuous beta-attenuation PM2.5 instrument with method **183** and a separate
daily gravimetric sampler with method **145**. See printed page 22 (PDF page 24):
https://www.state.nj.us/dep/airmon/pdf/nj-network-plan-2022.pdf.

The EPA AQS method table defines 88101/183 as the Thermo Scientific 5014i or
FH62C14-DHS with VSCC, beta attenuation, a continuous FEM. Its method-name family
does not uniquely distinguish these hardware models; the NJDEP plan identifies
the station instrument. Source:
https://aqs.epa.gov/aqsweb/documents/codetables/methods_criteria.html.

Both sources were reviewed on 2026-11-12. The plan was readable through the web
tool; direct local PDF download returned HTTP 403. This does not affect the EPA
CSV extraction. Actual methods and POCs in the 2023/2024 readings are audited in
`../Metadata/observed_instruments_2023_2024.csv`.

The cached AQS monitor-description file was extracted by EPA on 2026-06-26 and
reports the **last** method for each POC. That last-method field is not a method
history and must not replace the method code stored in each hourly observation.
