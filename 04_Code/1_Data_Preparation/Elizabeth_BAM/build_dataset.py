"""Build method-183 Elizabeth Lab datasets and GMT joins to AQA2020.

Run extract_epa_station.py once to populate the station-only source cache, then
run this script. Raw EPA values and all observed POCs are preserved; no averaging,
calibration, gap filling, zero-flooring or qualifier removal is performed.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from extract_epa_station import ROOT, RAW, WORKSPACE, sha256, write_csv
STUDY_START = datetime(2023, 5, 2, tzinfo=timezone.utc)
STUDY_STOP = datetime(2024, 9, 1, tzinfo=timezone.utc)
NYC = ZoneInfo('America/New_York')
SENSOR_PATH = project_path(WORKSPACE, 'Hojeily_Data/keystone_package_raw.csv')
EVENTS = [('Fire 1', '2023-06-06', '2023-06-10', 'EPA_BAM_Reference_Fire_1_2023-06-06_to_2023-06-09_NYC', 96), ('Fire 2', '2023-06-28', '2023-07-01', 'EPA_BAM_Reference_Fire_2_2023-06-28_to_2023-06-30_NYC', 72)]

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def stamp(row):
    return datetime.fromisoformat(row['Date GMT'] + 'T' + row['Time GMT']).replace(tzinfo=timezone.utc)

def add_times(row):
    utc = stamp(row)
    local = utc.astimezone(NYC)
    return {**row, 'Datetime UTC': utc.isoformat(), 'Datetime NYC': local.isoformat(), 'Date NYC': local.date().isoformat(), 'Time NYC': local.strftime('%H:%M')}

def hours(first, stop):
    current = first
    while current < stop:
        yield current
        current += timedelta(hours=1)

def summary(label, grid, observations, sensor, other_methods):
    grid = list(grid)
    selected = [observations[t] for t in grid if t in observations]
    values = [float(row['Sample Measurement']) for row in selected if row['Sample Measurement'] != '']
    return {'period': label, 'expected_hours': len(grid), 'BAM_records': len(selected), 'BAM_finite_measurements': len(values), 'hours_without_method183_record': sum((t not in observations for t in grid)), 'hours_with_other_hourly_method_but_no_183': sum((t not in observations and bool(other_methods.get(t)) for t in grid)), 'blank_BAM_measurements': sum((row['Sample Measurement'] == '' for row in selected)), 'sensor_rows': sum((t in sensor for t in grid)), 'paired_BAM_sensor_hours': sum((t in sensor and t in observations and (observations[t]['Sample Measurement'] != '') for t in grid)), 'negative_BAM_measurements': sum((v < 0 for v in values)), 'minimum_BAM': min(values) if values else None, 'maximum_BAM': max(values) if values else None, 'POCs': sorted({row['POC'] for row in selected}), 'method_names': sorted({row['Method Name'] for row in selected}), 'qualifier_counts': dict(sorted(Counter((row['Qualifier'] for row in selected)).items()))}

def main():
    extraction_path = project_path(ROOT, 'metadata/extraction_audit.json')
    extraction = json.loads(extraction_path.read_text(encoding='utf-8'))
    cached_path = project_path(ROOT, extraction['all_methods_station_extract']['file'])
    assert sha256(cached_path) == extraction['all_methods_station_extract']['sha256']
    for archive in extraction['archives']:
        assert sha256(project_path(WORKSPACE, archive['file_relative_to_workspace'])) == archive['sha256']
    source_rows = read_csv(cached_path)
    assert len(source_rows) == extraction['all_methods_station_extract']['rows']
    method183 = [row for row in source_rows if row['Method Code'] == '183']
    other_methods = defaultdict(set)
    for row in source_rows:
        if row['Method Code'] != '183':
            other_methods[stamp(row)].add(row['Method Code'])
    assert method183, 'No method-183 observations: do not substitute another method'
    for row in method183:
        assert (row['State Code'], row['County Code'], row['Site Num'], row['Parameter Code']) == ('34', '039', '0004', '88101')
        assert '5014' in row['Method Name'] and 'Beta' in row['Method Name']
        assert row['Units of Measure'] == 'Micrograms/cubic meter (LC)'
        if row['Sample Measurement'] != '':
            assert math.isfinite(float(row['Sample Measurement']))
    pocs = sorted({row['POC'] for row in method183})
    assert len(pocs) == 1, f'Multiple method-183 POCs {pocs}; keep separate and explicitly select before joining'
    observations = {}
    for row in method183:
        utc = stamp(row)
        assert utc not in observations, 'Duplicate station/hour/POC/method: never average automatically'
        observations[utc] = row
    sensor = {}
    with SENSOR_PATH.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        raw_fields = next(reader)
        assert raw_fields[:2] == ['Datetime', 'Datetime']
        sensor_fields = raw_fields[2:]
        for values in reader:
            utc = datetime.fromisoformat(values[0]).astimezone(timezone.utc)
            assert utc not in sensor
            sensor[utc] = dict(zip(sensor_fields, values[2:]))
    assert hashlib.md5(SENSOR_PATH.read_bytes()).hexdigest() == 'f74431fba1ea7093a01cdf4c2d64f469'
    raw_first, raw_stop = (min(sensor), max(sensor) + timedelta(hours=1))
    assert set(sensor) == set(hours(raw_first, raw_stop))
    fields = list(source_rows[0]) + ['Datetime UTC', 'Datetime NYC', 'Date NYC', 'Time NYC']
    outputs = []

    def export(path, columns, rows):
        rows = list(rows)
        write_csv(path, columns, rows)
        assert len(read_csv(path)) == len(rows)
        outputs.append({'file': str(path.relative_to(PROJECT_ROOT)), 'rows': len(rows), 'sha256': sha256(path)})
    study_rows = [add_times(row) for row in method183 if STUDY_START <= stamp(row) < STUDY_STOP]
    study_rows.sort(key=lambda row: row['Datetime UTC'])
    main_name = 'PM25_88101_Elizabeth_Lab_method183_2023-05-02_to_2024-08-31.csv'
    export(project_path(ROOT, main_name), fields, study_rows)
    export(project_path(ROOT, 'PM25_Elizabeth_Lab_method183_GMT_measurements.csv'), ['Date GMT', 'Time GMT', 'Sample Measurement'], ({key: row[key] for key in ['Date GMT', 'Time GMT', 'Sample Measurement']} for row in study_rows))
    raw_rows = [add_times(observations[t]) for t in sorted(sensor) if t in observations]
    export(project_path(ROOT, 'Hojeily_raw_period/PM25_Elizabeth_Lab_method183_Hojeily_raw_period.csv'), fields, raw_rows)
    grid_fields = ['Date GMT', 'Time GMT', 'Datetime UTC', 'Datetime NYC', 'Sample Measurement', 'Units of Measure', 'BAM Record Available', 'BAM Measurement Available', 'BAM Target Method Code', 'BAM Target POC', 'POC', 'Method Code', 'Method Name', 'Qualifier', 'Source File', 'Other Hourly Method Code(s)', 'BAM Availability Note']

    def aligned_row(utc):
        ref = observations.get(utc)
        return {'Date GMT': utc.strftime('%Y-%m-%d'), 'Time GMT': utc.strftime('%H:%M'), 'Datetime UTC': utc.isoformat(), 'Datetime NYC': utc.astimezone(NYC).isoformat(), **{key: ref[key] if ref else '' for key in ['Sample Measurement', 'Units of Measure', 'POC', 'Method Code', 'Method Name', 'Qualifier', 'Source File']}, 'BAM Record Available': ref is not None, 'BAM Measurement Available': ref is not None and ref['Sample Measurement'] != '', 'BAM Target Method Code': '183', 'BAM Target POC': pocs[0], 'Other Hourly Method Code(s)': ';'.join(sorted(other_methods.get(utc, set()))), 'BAM Availability Note': 'observed_method183' if ref and ref['Sample Measurement'] != '' else 'method183_record_blank' if ref else 'method183_absent_other_method_present' if other_methods.get(utc) else 'no_hourly_PM25_record'}
    export(project_path(ROOT, 'Hojeily_raw_period/PM25_Elizabeth_BAM_aligned_to_Hojeily_hours.csv'), grid_fields, (aligned_row(t) for t in sorted(sensor)))
    periods = [summary('Study period: 2023-05-02 to 2024-08-31 GMT', hours(STUDY_START, STUDY_STOP), observations, sensor, other_methods), summary('Exact raw Hojeily timestamps', sorted(sensor), observations, sensor, other_methods)]
    availability, missing_rows, event_details = ([], [], [])
    for event, first, stop, folder_name, expected in EVENTS:
        first_local = datetime.fromisoformat(first).replace(tzinfo=NYC)
        stop_local = datetime.fromisoformat(stop).replace(tzinfo=NYC)
        grid = list(hours(first_local.astimezone(timezone.utc), stop_local.astimezone(timezone.utc)))
        assert len(grid) == expected
        folder = project_path(ROOT, folder_name)
        ref_rows = [add_times(observations[t]) for t in grid if t in observations]
        export(project_path(folder, 'PM25_Elizabeth_Lab_method183.csv'), fields, ref_rows)
        join_fields = grid_fields + ['Sensor Package', 'Sensor Source File', 'Comparison Type'] + ['Sensor ' + key for key in sensor_fields]
        joined = []
        for utc in grid:
            s = sensor.get(utc)
            assert s is not None, f'Missing sensor hour {utc}'
            joined.append({**aligned_row(utc), 'Sensor Package': 'AQA2020', 'Sensor Source File': SENSOR_PATH.name, 'Comparison Type': 'Queens sensor versus Elizabeth Lab BAM; different sites', **{'Sensor ' + key: s[key] for key in sensor_fields}})
            if utc not in observations:
                missing_rows.append({'Period': event, 'Datetime UTC': utc.isoformat(), 'Datetime NYC': utc.astimezone(NYC).isoformat(), 'Reason': 'No method-183 EPA record'})
        export(project_path(folder, 'AQA2020_sensor_joined_Elizabeth_BAM_GMT.csv'), join_fields, joined)
        event_summary = summary(event, grid, observations, sensor, other_methods)
        periods.append(event_summary)
        event_details.append({**event_summary, 'start_NYC_inclusive': first_local.isoformat(), 'end_NYC_exclusive': stop_local.isoformat(), 'start_UTC_inclusive': grid[0].isoformat(), 'end_UTC_exclusive': stop_local.astimezone(timezone.utc).isoformat(), 'folder': folder_name})
    for year, month in [(year, month) for year in [2023, 2024] for month in range(1, 13)]:
        first = datetime(year, month, 1, tzinfo=timezone.utc)
        stop = datetime(year + (month == 12), 1 if month == 12 else month + 1, 1, tzinfo=timezone.utc)
        first, stop = (max(first, STUDY_START), min(stop, STUDY_STOP))
        if first < stop:
            row = summary(f'{year}-{month:02}', hours(first, stop), observations, sensor, other_methods)
            availability.append({k: v for k, v in row.items() if not isinstance(v, (dict, list))})
    export(project_path(ROOT, 'metadata/monthly_data_availability.csv'), list(availability[0]), availability)
    export(project_path(ROOT, 'metadata/wildfire_missing_BAM_hours.csv'), ['Period', 'Datetime UTC', 'Datetime NYC', 'Reason'], missing_rows)
    monitor_path = project_path(RAW, 'aqs_monitors.zip')
    with zipfile.ZipFile(monitor_path) as archive:
        with archive.open('aqs_monitors.csv') as stream:
            reader = csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
            monitor_fields = reader.fieldnames
            monitors = [r for r in reader if (r['State Code'], r['County Code'], r['Site Number'], r['Parameter Code']) == ('34', '039', '0004', '88101')]
    export(project_path(ROOT, 'metadata/station_monitor_descriptions.csv'), monitor_fields, monitors)
    source_info = [{'file_relative_to_workspace': str(path.relative_to(PROJECT_ROOT)), 'sha256': sha256(path)} for path in [SENSOR_PATH, monitor_path, extraction_path, cached_path, Path(__file__).resolve(), project_path(ROOT, 'extract_epa_station.py')]]
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'station': '34-039-0004', 'site_name': 'Elizabeth Lab', 'site_address': 'NJ Turnpike Interchange 13 Toll Plaza, Elizabeth, NJ', 'parameter_code': '88101', 'method_code': '183', 'selected_POC': pocs[0], 'observed_method_names': sorted({r['Method Name'] for r in method183}), 'study_start_inclusive_UTC': STUDY_START.isoformat(), 'study_stop_exclusive_UTC': STUDY_STOP.isoformat(), 'raw_Hojeily_first_UTC': raw_first.isoformat(), 'raw_Hojeily_last_UTC_inclusive': max(sensor).isoformat(), 'raw_Hojeily_hours': len(sensor), 'period_summaries': periods, 'wildfire_events': event_details, 'archive_sources': extraction['archives'], 'other_observed_instruments': extraction['observed_instruments'], 'sources': source_info, 'outputs': outputs, 'method_transition': {'last_observed_method183_UTC': max(observations).isoformat(), 'first_observed_method209_UTC': min((stamp(r) for r in source_rows if r['Method Code'] == '209')).isoformat(), 'handling': 'Method 209 is documented in the audit and availability flags but is not substituted into the requested method-183 series'}, 'measurement_handling': 'Original EPA strings, units and qualifiers preserved. No averaging, calibration, interpolation, zero flooring or qualifier removal; daily method 145 and other methods are excluded from final measurement files.', 'join_handling': 'Exact UTC/GMT timestamp equality; event windows use America/New_York civil dates (EDT). Full event grids retained; missing method-183 records and values remain blank and flagged.', 'sensor_fields': sensor_fields, 'sensor_datetime_handling': 'First of the duplicate raw Datetime columns is explicitly UTC; the second naive duplicate is not used as a join key', 'spatial_context': {'Elizabeth_Lab_latitude': 40.64144, 'Elizabeth_Lab_longitude': -74.208365, 'Queens_sensor_reference_site_latitude': 40.73614, 'Queens_sensor_reference_site_longitude': -73.82153, 'approx_distance_km': 34.273676562456075, 'interpretation': 'Cross-site comparison, not a collocated sensor calibration; local pollution and smoke gradients can contribute to differences'}, 'citations': {'EPA_hourly': 'https://aqs.epa.gov/aqsweb/airdata/download_files.html', 'NJDEP_2022_network_plan': 'https://www.state.nj.us/dep/airmon/pdf/nj-network-plan-2022.pdf', 'EPA_method_codes': 'https://aqs.epa.gov/aqsweb/documents/codetables/methods_criteria.html', 'Hojeily_raw': 'https://zenodo.org/records/16989885'}}
    project_path(ROOT, 'metadata/provenance_and_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'method': report['observed_method_names'], 'POC': pocs, 'summaries': periods}, indent=2), flush=True)
if __name__ == '__main__':
    main()
