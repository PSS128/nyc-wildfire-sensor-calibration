"""Rebuild the Queens College dataset from the original EPA hourly ZIP archives.

Run with Python 3.11+ from any working directory. Uses only the standard library.
With --download, curl downloads the six national hourly archives and monitor
metadata into the sibling Raw_Reference_Station_Readings folder first.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import argparse
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
OUTPUT = Path(__file__).resolve().parent
RAW = project_path(project_path(PROJECT_ROOT, 'Raw_Reference_Station_Readings'), 'EPA_hourly_2023_2024')
BASE_URL = 'https://aqs.epa.gov/aqsweb/airdata/'
POLLUTANTS = {'PM25': '88101', 'O3': '44201', 'NO2': '42602'}
START = '2023-05-02'
STOP = '2024-09-01'
JUNE_START = '2023-06-01'
JUNE_STOP = '2023-07-01'
REQUIRED = {'State Code', 'County Code', 'Site Num', 'Parameter Code', 'POC', 'Date GMT', 'Time GMT', 'Sample Measurement', 'Units of Measure', 'Method Code', 'Method Name', 'Qualifier'}

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def source_info(path, **extra):
    headers_path = path.with_name(path.name + '.headers.txt')
    headers = {}
    if headers_path.exists():
        for line in headers_path.read_text(encoding='utf-8').splitlines():
            if ':' in line:
                key, value = line.split(':', 1)
                headers[key.lower()] = value.strip()
    return {'file': path.name, 'file_relative_to_workspace': relative_key(path), 'url': BASE_URL + path.name, 'download_response_date_utc': headers.get('date'), 'http_last_modified': headers.get('last-modified'), 'http_etag': headers.get('etag'), 'bytes': path.stat().st_size, 'sha256': sha256(path), **extra}

def download():
    RAW.mkdir(parents=True, exist_ok=True)
    names = [f'hourly_{code}_{year}.zip' for code in POLLUTANTS.values() for year in (2023, 2024)]
    names.append('aqs_monitors.zip')
    for name in names:
        print(f'Downloading {name}', flush=True)
        subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--connect-timeout', '30', '--max-time', '600', '--silent', '--show-error', '--dump-header', str(project_path(RAW, name + '.headers.txt')), '--output', str(project_path(RAW, name)), BASE_URL + name], check=True)

def filter_archive(path, code):
    """Parse complete CSV records, preserving EPA strings and all POCs/methods."""
    retained = []
    count = 0
    station_count = 0
    with zipfile.ZipFile(path) as archive:
        members = [entry for entry in archive.infolist() if entry.filename.lower().endswith('.csv')]
        if len(members) != 1:
            raise ValueError(f'Expected one CSV in {path.name}')
        with archive.open(members[0]) as binary:
            reader = csv.reader(io.TextIOWrapper(binary, encoding='utf-8-sig', newline=''))
            fields = next(reader)
            if not REQUIRED.issubset(fields):
                raise ValueError(f'Missing columns in {path.name}: {REQUIRED - set(fields)}')
            indexes = {name: fields.index(name) for name in REQUIRED}
            for values in reader:
                count += 1
                if len(values) != len(fields):
                    raise ValueError(f'Invalid record length in {path.name}, record {count}')
                if values[indexes['State Code']] != '36':
                    continue
                if values[indexes['County Code']] != '081' or values[indexes['Site Num']] != '0124':
                    continue
                if values[indexes['Parameter Code']] != code:
                    raise ValueError(f'Unexpected parameter in {path.name}')
                station_count += 1
                if START <= values[indexes['Date GMT']] < STOP:
                    row = dict(zip(fields, values))
                    row['Source File'] = path.name
                    retained.append(row)
    print(f'{path.name}: scanned {count:,}; station {station_count:,}; retained {len(retained):,}', flush=True)
    return (fields, retained, source_info(path, csv_member=members[0].filename, csv_uncompressed_bytes=members[0].file_size, csv_crc32=f'{members[0].CRC:08x}', national_rows_scanned=count, station_rows_all_dates=station_count, retained_rows=len(retained), crc_verified_by_reading_entire_csv=True))

def monitor_metadata():
    path = project_path(RAW, 'aqs_monitors.zip')
    with zipfile.ZipFile(path) as archive:
        with archive.open('aqs_monitors.csv') as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary, encoding='utf-8-sig', newline=''))
            fields = reader.fieldnames
            records = [row for row in reader if row['State Code'] == '36' and row['County Code'] == '081' and (row['Site Number'] == '0124') and (row['Parameter Code'] in POLLUTANTS.values())]
    write_csv(project_path(project_path(OUTPUT, 'metadata'), 'station_monitor_descriptions.csv'), fields, records)
    return source_info(path, retained_monitor_description_rows=len(records))

def summarize(label, code, rows, period, start, stop):
    expected = int((datetime.fromisoformat(stop) - datetime.fromisoformat(start)).total_seconds() / 3600)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['POC'], row['Method Code'], row['Method Name'], row['Units of Measure']].append(row)
    result = []
    for (poc, method, name, units), group in sorted(grouped.items()):
        times = [row['Date GMT'] + ' ' + row['Time GMT'] for row in group]
        counts = Counter(times)
        values = [float(row['Sample Measurement']) for row in group if row['Sample Measurement'] != '']
        qualifiers = Counter((row['Qualifier'] for row in group if row['Qualifier']))
        result.append({'Pollutant': label, 'Parameter Code': code, 'Period': period, 'POC': poc, 'Method Code': method, 'Method Name': name, 'Units of Measure': units, 'Rows': len(group), 'Unique GMT Hours': len(counts), 'Expected GMT Hours in Period': expected, 'Hours Without Record for This POC and Method': expected - len(counts), 'First GMT': min(times), 'Last GMT': max(times), 'Hours with Multiple Rows in Same POC and Method': sum((n > 1 for n in counts.values())), 'Extra Rows at Same Hour in Same POC and Method': len(group) - len(counts), 'Blank Measurements': len(group) - len(values), 'Negative Measurements': sum((v < 0 for v in values)), 'Minimum Measurement': min(values) if values else '', 'Maximum Measurement': max(values) if values else '', 'Rows with Qualifier': sum(qualifiers.values()), 'Qualifier Counts JSON': json.dumps(dict(sorted(qualifiers.items())))})
    return result

def audit_and_summaries(label, code, rows, fields):
    assert rows, f'No rows retained for {label}'
    for row in rows:
        assert (row['State Code'], row['County Code'], row['Site Num'], row['Parameter Code']) == ('36', '081', '0124', code)
        assert START <= row['Date GMT'] < STOP
        assert datetime.strptime(row['Date GMT'] + ' ' + row['Time GMT'], '%Y-%m-%d %H:%M').minute == 0
        assert row['POC'] and row['Method Code'] and row['Units of Measure']
    signatures = Counter((tuple((row[field] for field in fields)) for row in rows))
    identity = Counter(((row['Date GMT'], row['Time GMT'], row['POC'], row['Method Code']) for row in rows))
    by_time = defaultdict(set)
    by_poc_time = defaultdict(set)
    for row in rows:
        timestamp = row['Date GMT'] + ' ' + row['Time GMT']
        by_time[timestamp].add(row['POC'])
        by_poc_time[timestamp, row['POC']].add(row['Method Code'])
    return {'pollutant': label, 'parameter_code': code, 'rows': len(rows), 'unique_gmt_hours': len(by_time), 'pocs': sorted({row['POC'] for row in rows}), 'method_codes': sorted({row['Method Code'] for row in rows}), 'units': sorted({row['Units of Measure'] for row in rows}), 'gmt_hours_with_multiple_pocs': sum((len(pocs) > 1 for pocs in by_time.values())), 'poc_hours_with_multiple_methods': sum((len(methods) > 1 for methods in by_poc_time.values())), 'duplicate_poc_method_gmt_keys': sum((n > 1 for n in identity.values())), 'extra_rows_at_duplicate_poc_method_gmt_keys': sum((n - 1 for n in identity.values() if n > 1)), 'exact_duplicate_source_rows': sum((n - 1 for n in signatures.values() if n > 1)), 'all_rows_match_station_parameter_and_utc_period': True, 'all_times_on_hour': True}

def add_epa_preferred_pm25(report):
    """Select EPA-recommended data versions without averaging any measurements."""
    source = project_path(OUTPUT, 'PM25_88101_Queens_2023-05-02_to_2024-08-31.csv')
    with source.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        original = list(reader)
    chosen = [r for r in original if (r['POC'], r['Method Code']) in {('24', '736'), ('4', '636')}]
    chosen_keys = [(r['Date GMT'], r['Time GMT']) for r in chosen]
    assert len(chosen_keys) == len(set(chosen_keys)), 'EPA-preferred series must have one row per hour'
    assert set(chosen_keys) == {(r['Date GMT'], r['Time GMT']) for r in original}, 'Selection must preserve all available hours'
    june = [r for r in chosen if JUNE_START <= r['Date GMT'] < JUNE_STOP]
    paths = []
    for relative, subset in [('EPA_preferred/PM25_88101_Queens_2023-05-02_to_2024-08-31.csv', chosen), ('EPA_preferred/June_2023/PM25_88101_Queens_2023-06.csv', june)]:
        path = project_path(OUTPUT, relative)
        write_csv(path, fields, subset)
        with path.open(newline='', encoding='utf-8') as handle:
            assert list(csv.DictReader(handle)) == subset
        paths.append({'file': relative_key(project_path(OUTPUT, relative)), 'rows': len(subset), 'sha256': sha256(path)})
    report['outputs'] = [o for o in report['outputs'] if '/PM25_Recommended_736_636/' not in o['file']] + paths
    report['epa_preferred_pm25'] = {'policy': 'Use POC 24 / method 736 (corrected T640), then POC 4 / method 636 (T640 with Network Data Alignment). Exclude original POC 4 / method 236, per EPA advisory.', 'policy_source': BASE_URL + 'Data_Advisory_PM25_88101_Pregen_Files.pdf', 'selection_is_epa_recommendation_not_claim_of_exact_study_data_version': True, 'rows_full_period': len(chosen), 'rows_june_2023': len(june), 'missing_hour_slots_full_period': report['expected_hour_slots_full_period'] - len(chosen), 'missing_hour_slots_june_2023': 720 - len(june), 'excluded_original_version_rows': len(original) - len(chosen), 'unique_gmt_key_verified': True, 'all_available_hours_preserved': True, 'qualifiers_preserved': True}

def add_documentation_metadata(report):
    docs = project_path(RAW, 'source_documentation')
    urls = {'ea5c00205_si_001.pdf': 'https://ndownloader.figshare.com/files/60624567', 'figshare_article_30951270.json': 'https://api.figshare.com/v2/articles/30951270', 'EPA_PM25_advisory.pdf': BASE_URL + 'Data_Advisory_PM25_88101_Pregen_Files.pdf', 'aqs_qualifiers.csv': 'https://aqs.epa.gov/aqsweb/documents/codetables/qualifiers.csv'}
    report['supporting_documentation'] = [{'file': name, 'url': url, 'bytes': project_path(docs, name).stat().st_size, 'sha256': sha256(project_path(docs, name)), 'file_relative_to_workspace': relative_key(project_path(docs, name))} for name, url in urls.items() if project_path(docs, name).exists()]
    record_path = project_path(docs, 'figshare_article_30951270.json')
    pdf_path = project_path(docs, 'ea5c00205_si_001.pdf')
    if record_path.exists() and pdf_path.exists():
        record = json.loads(record_path.read_text(encoding='utf-8'))
        expected = next((f['computed_md5'] for f in record['files'] if f['name'] == pdf_path.name))
        with pdf_path.open('rb') as handle:
            actual = hashlib.file_digest(handle, 'md5').hexdigest()
        assert actual == expected, 'Study supplement must match publisher checksum'
        report['study_supplement_publisher_md5_verified'] = actual
    qualifiers_path = project_path(docs, 'aqs_qualifiers.csv')
    if qualifiers_path.exists():
        observed = set()
        for label, code in POLLUTANTS.items():
            with project_path(OUTPUT, f'{label}_{code}_Queens_2023-05-02_to_2024-08-31.csv').open(newline='', encoding='utf-8') as handle:
                observed.update((r['Qualifier'] for r in csv.DictReader(handle) if r['Qualifier']))
        with qualifiers_path.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            definitions = [r for r in reader if r['Qualifier Code'] in observed]
        assert {r['Qualifier Code'] for r in definitions} == observed
        write_csv(project_path(project_path(OUTPUT, 'metadata'), 'observed_qualifier_definitions.csv'), fields, definitions)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download fresh EPA source archives before rebuilding')
    args = parser.parse_args()
    if args.download:
        download()
    project_path(OUTPUT, 'metadata').mkdir(parents=True, exist_ok=True)
    sources, summaries, audits, monthly = ([], [], [], [])
    outputs = []
    for label, code in POLLUTANTS.items():
        all_rows = []
        fields = None
        for year in (2023, 2024):
            source_fields, rows, source = filter_archive(project_path(RAW, f'hourly_{code}_{year}.zip'), code)
            if fields is not None and fields != source_fields:
                raise ValueError('Source columns differ between years')
            fields = source_fields
            all_rows.extend(rows)
            sources.append(source)
        all_rows.sort(key=lambda r: (r['Date GMT'], r['Time GMT'], int(r['POC']), r['Method Code'], r['Source File']))
        june = [r for r in all_rows if JUNE_START <= r['Date GMT'] < JUNE_STOP]
        audits.append(audit_and_summaries(label, code, all_rows, fields))
        for relative, subset in [(f'{label}_{code}_Queens_2023-05-02_to_2024-08-31.csv', all_rows), (f'June_2023/{label}_{code}_Queens_2023-06.csv', june)]:
            path = project_path(OUTPUT, relative)
            write_csv(path, fields + ['Source File'], subset)
            with path.open(newline='', encoding='utf-8') as handle:
                assert list(csv.DictReader(handle)) == subset
            outputs.append({'file': relative_key(project_path(OUTPUT, relative)), 'rows': len(subset), 'sha256': sha256(path)})
        summaries.extend(summarize(label, code, all_rows, '2023-05-02_to_2024-08-31', START, STOP))
        summaries.extend(summarize(label, code, june, 'June_2023', JUNE_START, JUNE_STOP))
        month_groups = defaultdict(list)
        for row in all_rows:
            month_groups[row['Date GMT'][:7], row['POC'], row['Method Code']].append(row)
        for (month, poc, method), group in sorted(month_groups.items()):
            monthly.append({'Pollutant': label, 'Parameter Code': code, 'Month GMT': month, 'POC': poc, 'Method Code': method, 'Rows': len(group), 'Unique GMT Hours': len({(r['Date GMT'], r['Time GMT']) for r in group}), 'Rows with Qualifier': sum((bool(r['Qualifier']) for r in group))})
        print(f'Wrote {label}: full period {len(all_rows):,}; June {len(june):,}', flush=True)
    sources.append(monitor_metadata())
    write_csv(project_path(project_path(OUTPUT, 'metadata'), 'instrument_poc_summary.csv'), list(summaries[0]), summaries)
    write_csv(project_path(project_path(OUTPUT, 'metadata'), 'monthly_row_counts.csv'), list(monthly[0]), monthly)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'station': '36-081-0124', 'date_basis': 'Date GMT (UTC)', 'period_start_inclusive': START + 'T00:00:00Z', 'period_end_exclusive': STOP + 'T00:00:00Z', 'expected_hour_slots_full_period': int((datetime.fromisoformat(STOP) - datetime.fromisoformat(START)).total_seconds() / 3600), 'expected_hour_slots_june_2023': 720, 'measurement_transformations': 'EPA strings and every qualifying row preserved in complete extracts. The separate EPA-preferred PM2.5 view selects corrected/aligned versions. No averaging, deduplication, imputation, unit conversion, or qualifier exclusion.', 'validation': audits, 'outputs': outputs, 'sources': sources}
    add_epa_preferred_pm25(report)
    add_documentation_metadata(report)
    project_path(project_path(OUTPUT, 'metadata'), 'provenance_and_validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audits, indent=2), flush=True)
if __name__ == '__main__':
    main()
