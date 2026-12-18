"""Create wildfire-event subsets using America/New_York calendar dates.

Run with Python 3.11+ and an available IANA America/New_York timezone database.
Uses existing full-period CSVs and their manifest; no downloads are needed.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parent
NYC = ZoneInfo('America/New_York')
WINDOWS = [('EPA_Reference_Fire_1_2023-06-06_to_2023-06-09_NYC', '2023-06-06', '2023-06-09'), ('EPA_Reference_Fire_2_2023-06-28_to_2023-06-30_NYC', '2023-06-28', '2023-06-30')]
SOURCES = {'PM25': ('88101', 'EPA_preferred/PM25_88101_Queens_2023-05-02_to_2024-08-31.csv'), 'O3': ('44201', 'O3_44201_Queens_2023-05-02_to_2024-08-31.csv'), 'NO2': ('42602', 'NO2_42602_Queens_2023-05-02_to_2024-08-31.csv'), 'PM25_all_POCs': ('88101', 'PM25_88101_Queens_2023-05-02_to_2024-08-31.csv')}
NYC_FIELDS = ['Datetime NYC', 'Date NYC', 'Time NYC']

def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        return (reader.fieldnames, list(reader))

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    expected_rows = [{key: str(value) for key, value in row.items()} for row in rows]
    assert read_csv(path) == (fields, expected_rows), f'CSV readback mismatch: {path}'

def utc_timestamp(row):
    return datetime.strptime(row['Date GMT'] + ' ' + row['Time GMT'], '%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc)

def main():
    parent_manifest_path = project_path(ROOT, 'metadata/provenance_and_validation.json')
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding='utf-8'))
    expected_hashes = manifest_hashes(parent_manifest, ROOT)
    loaded = {}
    for name, (code, relative) in SOURCES.items():
        path = project_path(ROOT, relative)
        digest = sha256(path)
        assert digest == expected_hashes[relative], f'Parent dataset checksum mismatch: {relative}'
        fields, rows = read_csv(path)
        loaded[name] = (code, relative, digest, fields, rows)
    for folder, first_date, last_date in WINDOWS:
        destination = project_path(ROOT, folder)
        local_start = datetime.fromisoformat(first_date).replace(tzinfo=NYC)
        local_stop = (datetime.fromisoformat(last_date) + timedelta(days=1)).replace(tzinfo=NYC)
        start = local_start.astimezone(timezone.utc)
        stop = local_stop.astimezone(timezone.utc)
        expected_count = int((stop - start).total_seconds() / 3600)
        expected_times = {start + timedelta(hours=i) for i in range(expected_count)}
        outputs, availability = ([], [])
        for label, (code, relative, digest, fields, source_rows) in loaded.items():
            selected = []
            timestamps = []
            for source_row in source_rows:
                stamp = utc_timestamp(source_row)
                if not start <= stamp < stop:
                    continue
                assert (source_row['State Code'], source_row['County Code'], source_row['Site Num'], source_row['Parameter Code']) == ('36', '081', '0124', code)
                assert stamp.minute == 0
                local = stamp.astimezone(NYC)
                assert first_date <= local.date().isoformat() <= last_date
                row = dict(source_row)
                row.update({'Datetime NYC': local.isoformat(), 'Date NYC': local.date().isoformat(), 'Time NYC': local.strftime('%H:%M')})
                assert all((row[key] == source_row[key] for key in fields))
                selected.append(row)
                timestamps.append(stamp)
            assert selected, f'No data for {folder}/{label}'
            assert timestamps == sorted(timestamps)
            if label != 'PM25_all_POCs':
                assert len(timestamps) == len(set(timestamps)), f'Multiple readings per hour: {label}'
            if label == 'PM25':
                assert {(r['POC'], r['Method Code']) for r in selected} == {('24', '736')}
            identity = [(r['Date GMT'], r['Time GMT'], r['POC'], r['Method Code']) for r in selected]
            assert len(identity) == len(set(identity))
            output_relative = 'all_POCs/PM25_88101_Queens.csv' if label == 'PM25_all_POCs' else f'{label}_{code}_Queens.csv'
            path = project_path(destination, output_relative)
            write_csv(path, fields + NYC_FIELDS, selected)
            missing = sorted(expected_times - set(timestamps))
            streams = Counter(((r['POC'], r['Method Code']) for r in selected))
            outputs.append({'file': relative_key(project_path(destination, output_relative)), 'sha256': sha256(path), 'rows': len(selected), 'pollutant': label, 'parameter_code': code, 'unique_gmt_hours': len(set(timestamps)), 'expected_hour_slots': expected_count, 'missing_hours': len(missing), 'missing_datetimes_utc': [t.isoformat() for t in missing], 'missing_datetimes_nyc': [t.astimezone(NYC).isoformat() for t in missing], 'first_observed_nyc': selected[0]['Datetime NYC'], 'last_observed_nyc': selected[-1]['Datetime NYC'], 'poc_method_counts': [{'poc': poc, 'method_code': method, 'rows': count} for (poc, method), count in sorted(streams.items())], 'units': sorted({r['Units of Measure'] for r in selected}), 'qualifier_counts': dict(sorted(Counter((r['Qualifier'] for r in selected)).items())), 'source_csv_relative_to_workspace': relative_key(project_path(ROOT, relative)), 'source_csv_sha256': digest, 'source_download_urls': sorted({'https://aqs.epa.gov/aqsweb/airdata/' + r['Source File'] for r in selected}), 'original_source_fields_unchanged_verified': True, 'station_parameter_local_dates_and_unique_poc_method_gmt_keys_verified': True, 'output_readback_verified': True})
            availability.append({'Pollutant': label, 'CSV': relative_key(path), 'Expected Hours': expected_count, 'Available Hours': len(set(timestamps)), 'Missing Hours': len(missing), 'Rows': len(selected)})
        write_csv(project_path(destination, 'metadata/availability_summary.csv'), list(availability[0]), availability)
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'station': '36-081-0124', 'window': folder, 'data_category': 'EPA reference-station readings; main PM2.5 uses EPA-published corrected values.', 'timezone': 'America/New_York', 'date_basis': 'NYC civil calendar dates, including daylight saving time', 'first_local_date_inclusive': first_date, 'last_local_date_inclusive': last_date, 'start_nyc_inclusive': local_start.isoformat(), 'end_nyc_exclusive': local_stop.isoformat(), 'start_utc_inclusive': start.isoformat(), 'end_utc_exclusive': stop.isoformat(), 'expected_hour_slots': expected_count, 'measurement_transformations': 'None. Original EPA fields preserved; three NYC timestamp fields added. No averaging, unit conversion, interpolation, deduplication, or qualifier removal.', 'pm25_selection': 'Main PM25 file retains EPA-preferred POC 24 / method 736 only. all_POCs contains original POC 4 / method 236 and corrected POC 24 / method 736 separately.', 'parent_manifest_relative_to_workspace': relative_key(parent_manifest_path), 'parent_manifest_sha256': sha256(parent_manifest_path), 'outputs': outputs}
        project_path(destination, 'metadata/provenance_and_validation.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        table = '\n'.join((f"| {r['Pollutant']} | [{Path(r['CSV']).name}]({r['CSV']}) | {r['Rows']} | {r['Available Hours']} | {r['Missing Hours']} |" for r in availability))
        readme = f"# {folder}: Queens College reference readings\n\n**{first_date} through {last_date}, inclusive, in America/New_York (EDT, UTC-04:00).** Station 36-081-0124. Each pollutant has its own hourly CSV.\n\n**Data category: EPA reference-station readings.** Main PM2.5 files use EPA-published corrected values. The original and corrected PM2.5 versions are preserved separately in `all_POCs`.\n\nThe UTC interval is **{start.isoformat()} inclusive to {stop.isoformat()} exclusive**, representing {expected_count} possible hourly slots. Missing hours have not been filled.\n\n| Compound | File | Rows | Available hours | Missing hours |\n| --- | --- | ---: | ---: | ---: |\n{table}\n\nMain PM2.5 uses corrected T640 **POC 24 / method 736**, consistent with the parent dataset's EPA-preferred series. `all_POCs/PM25_88101_Queens.csv` preserves the original **POC 4 / method 236** and corrected records separately. Do not average or join that file using timestamp alone. O3 uses POC 1 / method 087; NO2 uses POC 1 / method 574. The [parent instrument notes](../metadata/study_instrument_check.md) explain study-version uncertainty.\n\nAll original 24 EPA columns and `Source File` are preserved, including Date GMT, Time GMT, Sample Measurement, Units of Measure, POC, Method Code, and Qualifier. `Datetime NYC`, `Date NYC`, and `Time NYC` are added for convenient inspection. NYC timestamps were derived from GMT using America/New_York; EPA's original `Date Local` and `Time Local` are local **standard** time and are one hour behind EDT during these windows. They were preserved unchanged and were not used to select NYC calendar dates.\n\nUnits remain unchanged: PM2.5 in micrograms/cubic meter (LC), O3 in ppm, and NO2 in ppb. Multiply O3 by 1,000 in a separate analysis column when comparing with the study's ppb values. Qualifiers, including Canadian-fire flag `IF`, are retained. There was no averaging, unit conversion, clipping, interpolation, or removal of flagged measurements.\n\nThese subsets use the full-period parent CSVs, including any July 1 UTC records belonging to June 30 in NYC. Source-file hashes were checked against the parent manifest before filtering. [Provenance and validation](metadata/provenance_and_validation.json) records the exact boundaries, hashes, POC/method counts, and missing timestamps. [Availability summary](metadata/availability_summary.csv) is metadata rather than measurements.\n\nRecreate both event folders with `python build_wildfire_windows.py` from the parent dataset folder. Source: the previously downloaded [EPA hourly archives](https://aqs.epa.gov/aqsweb/airdata/download_files.html); no new data were downloaded.\n"
        project_path(destination, 'README.md').write_text(rewrite_document_links(readme, project_path(destination, 'README.md')), encoding='utf-8')
        print(json.dumps({'folder': str(destination), 'local_dates': [first_date, last_date], 'availability': availability}, indent=2))
if __name__ == '__main__':
    main()
