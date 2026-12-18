"""Check source fidelity, exact date/method selection and all UTC sensor joins."""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from extract_epa_station import ROOT, WORKSPACE, sha256

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def stamp(row):
    return datetime.strptime(row['Date GMT'] + ' ' + row['Time GMT'], '%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc)

def main():
    manifest = json.loads(project_path(ROOT, 'metadata/provenance_and_validation.json').read_text(encoding='utf-8'))
    extraction = json.loads(project_path(ROOT, 'metadata/extraction_audit.json').read_text(encoding='utf-8'))
    for item in manifest['sources'] + manifest['archive_sources']:
        assert sha256(project_path(WORKSPACE, item['file_relative_to_workspace'])) == item['sha256']
    for item in manifest['outputs']:
        path = project_path(ROOT, item['file'])
        assert sha256(path) == item['sha256']
        assert len(read_csv(path)) == item['rows']
    assert [(a['file'], a['national_rows_scanned']) for a in extraction['archives']] == [('hourly_88101_2023.zip', 9350315), ('hourly_88101_2024.zip', 8139551)]
    assert all((a['full_member_read_CRC_verified'] for a in extraction['archives']))
    all_source = read_csv(project_path(ROOT, extraction['all_methods_station_extract']['file']))
    selected = [row for row in all_source if row['Method Code'] == '183']
    alternate_methods = {}
    for row in all_source:
        if row['Method Code'] != '183':
            alternate_methods.setdefault(stamp(row), set()).add(row['Method Code'])
    assert {row['POC'] for row in selected} == {'3'}
    by_utc = {}
    for row in selected:
        assert (row['State Code'], row['County Code'], row['Site Num'], row['Parameter Code'], row['Method Code']) == ('34', '039', '0004', '88101', '183')
        utc = stamp(row)
        assert utc not in by_utc
        by_utc[utc] = row
    raw_sensor = {}
    with project_path(WORKSPACE, 'Hojeily_Data/keystone_package_raw.csv').open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for values in reader:
            utc = datetime.fromisoformat(values[0])
            assert utc not in raw_sensor
            raw_sensor[utc] = dict(zip(header[2:], values[2:]))
    study_first = datetime(2023, 5, 2, tzinfo=timezone.utc)
    study_stop = datetime(2024, 9, 1, tzinfo=timezone.utc)
    study_keys = {utc for utc in by_utc if study_first <= utc < study_stop}
    main_path = project_path(ROOT, 'PM25_88101_Elizabeth_Lab_method183_2023-05-02_to_2024-08-31.csv')
    study = read_csv(main_path)
    assert {stamp(row) for row in study} == study_keys
    assert len(study) == len(study_keys)
    original_fields = list(all_source[0])
    for row in study:
        assert {key: row[key] for key in original_fields} == by_utc[stamp(row)]
        assert datetime.fromisoformat(row['Datetime UTC']) == stamp(row)
        assert datetime.fromisoformat(row['Datetime NYC']) == stamp(row)
    minimal = read_csv(project_path(ROOT, 'PM25_Elizabeth_Lab_method183_GMT_measurements.csv'))
    assert minimal == [{key: row[key] for key in ['Date GMT', 'Time GMT', 'Sample Measurement']} for row in study]
    raw_period = read_csv(project_path(ROOT, 'Hojeily_raw_period/PM25_Elizabeth_Lab_method183_Hojeily_raw_period.csv'))
    assert {stamp(row) for row in raw_period} == set(by_utc) & set(raw_sensor)
    for row in raw_period:
        assert {key: row[key] for key in original_fields} == by_utc[stamp(row)]
    aligned = read_csv(project_path(ROOT, 'Hojeily_raw_period/PM25_Elizabeth_BAM_aligned_to_Hojeily_hours.csv'))
    assert len(aligned) == len(raw_sensor) == 11737
    assert {stamp(row) for row in aligned} == set(raw_sensor)

    def check_alignment(row):
        utc = stamp(row)
        original = by_utc.get(utc)
        assert (row['BAM Record Available'] == 'True') == (original is not None)
        assert (row['BAM Measurement Available'] == 'True') == (original is not None and original['Sample Measurement'] != '')
        for key in ['Sample Measurement', 'Units of Measure', 'POC', 'Method Code', 'Method Name', 'Qualifier', 'Source File']:
            assert row[key] == (original[key] if original else '')
        assert (row['BAM Target Method Code'], row['BAM Target POC']) == ('183', '3')
        assert row['Other Hourly Method Code(s)'] == ';'.join(sorted(alternate_methods.get(utc, set())))
        expected_note = 'observed_method183' if original and original['Sample Measurement'] != '' else 'method183_record_blank' if original else 'method183_absent_other_method_present' if alternate_methods.get(utc) else 'no_hourly_PM25_record'
        assert row['BAM Availability Note'] == expected_note
    for row in aligned:
        check_alignment(row)
    event_checks, all_missing = ([], [])
    for event in manifest['wildfire_events']:
        folder = project_path(ROOT, event['folder'])
        references = read_csv(project_path(folder, 'PM25_Elizabeth_Lab_method183.csv'))
        joined = read_csv(project_path(folder, 'AQA2020_sensor_joined_Elizabeth_BAM_GMT.csv'))
        start, stop = (datetime.fromisoformat(event['start_UTC_inclusive']), datetime.fromisoformat(event['end_UTC_exclusive']))
        expected_stamps = [start + timedelta(hours=n) for n in range(int((stop - start).total_seconds() / 3600))]
        assert [stamp(row) for row in joined] == expected_stamps
        assert len(joined) == (96 if event['period'] == 'Fire 1' else 72)
        assert [stamp(row) for row in references] == [t for t in expected_stamps if t in by_utc]
        for row in references:
            assert {key: row[key] for key in original_fields} == by_utc[stamp(row)]
        for row in joined:
            check_alignment(row)
            utc = stamp(row)
            assert datetime.fromisoformat(row['Datetime UTC']) == utc
            assert datetime.fromisoformat(row['Datetime NYC']) == utc
            assert datetime.fromisoformat(row['Datetime NYC']).utcoffset() == timedelta(hours=-4)
            for key, value in raw_sensor[utc].items():
                assert row['Sensor ' + key] == value
            if utc not in by_utc:
                all_missing.append((event['period'], utc))
        paired_count = sum((row['BAM Measurement Available'] == 'True' for row in joined))
        assert paired_count == event['paired_BAM_sensor_hours']
        event_checks.append({'event': event['period'], 'joined_hour_slots': len(joined), 'available_BAM_records': len(references), 'paired_finite_measurements': paired_count, 'missing_BAM_records': len(joined) - len(references), 'all_original_EPA_values_preserved': True, 'all_sensor_fields_preserved': True, 'exact_GMT_join_and_NYC_date_window_verified': True})
    missing = read_csv(project_path(ROOT, 'metadata/wildfire_missing_BAM_hours.csv'))
    assert {(r['Period'], datetime.fromisoformat(r['Datetime UTC'])) for r in missing} == set(all_missing)
    monthly = read_csv(project_path(ROOT, 'metadata/monthly_data_availability.csv'))
    assert sum((int(r['expected_hours']) for r in monthly)) == 11712
    assert sum((int(r['BAM_records']) for r in monthly)) == len(study)
    assert sum((int(r['negative_BAM_measurements']) for r in monthly)) == sum((float(r['Sample Measurement']) < 0 for r in study if r['Sample Measurement'] != ''))
    validation = {'station': '34-039-0004', 'parameter': '88101', 'method_code': '183', 'POC': '3', 'study_period_rows': len(study), 'study_period_expected_hours': 11712, 'all_raw_Hojeily_timestamps_preserved': len(aligned), 'event_checks': event_checks, 'all_source_archive_and_output_hashes_verified': True, 'national_archive_CRC_and_record_counts_verified': True, 'all_exported_measurements_match_station_source_records': True, 'method_145_and_other_methods_excluded_from_final_measurement_files': True, 'no_averaging_interpolation_or_qualifier_removal': True, 'missing_measurements_blank_and_flagged': True}
    project_path(ROOT, 'metadata/final_validation.json').write_text(json.dumps(validation, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(validation, indent=2))
if __name__ == '__main__':
    main()
