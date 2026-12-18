# Queens College reference datasets

Station **36-081-0124**. Study period: **May 2, 2023 through August 31, 2024 UTC**. Full-period, June, and wildfire selections are separate.

- `PM25_Recommended_736_636`: corrected POC 24 / method 736 followed by aligned POC 4 / method 636; 11,602 observed study-period hours. Both wildfire windows use 736.
- `PM25_Original_236`: selected original POC 4 / method 236 wildfire records for sensitivity checks.
- `PM25_All_POCs`: complete PM2.5 selections, preserving overlapping original and corrected streams separately. A GMT timestamp alone is not unique here.
- `O3_and_NO2`: separate pollutant files; EPA O3 remains ppm and NO2 remains ppb.
- `Normal_Conditions`: author's retained ordinary-condition hours and the original train/test split, joined to reference readings.
- `Event_Metadata` and `Metadata`: provenance, availability, instrument checks, and qualifiers.

F1 is June 6–9, 2023 NYC time (96 hourly slots); F2 is June 28–30 (72). Their UTC intervals begin at 04:00 and stop at 04:00 on June 10 and July 1 respectively. EPA Local fields are standard time, so use GMT for joining.

See `Metadata/study_instrument_check.md` for instrument/version uncertainty. These are EPA reference readings; method 736/636 corrections were published by EPA.

Contents:

- [Event_Metadata/](<Event_Metadata>)
- [Metadata/](<Metadata>)
- [Normal_Conditions/](<Normal_Conditions>)
- [O3_and_NO2/](<O3_and_NO2>)
- [PM25_All_POCs/](<PM25_All_POCs>)
- [PM25_Original_236/](<PM25_Original_236>)
- [PM25_Recommended_736_636/](<PM25_Recommended_736_636>)
