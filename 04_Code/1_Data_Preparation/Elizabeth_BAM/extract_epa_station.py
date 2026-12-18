"""Extract Elizabeth Lab hourly PM2.5 rows from the existing national ZIPs.

Retain all observed station methods for an instrument audit. The final dataset
builder separately selects the requested method 183; no POCs are averaged.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
RAW = project_path(WORKSPACE, 'Raw_Reference_Station_Readings/EPA_hourly_2023_2024')

def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)

def main():
    source_manifest = json.loads(project_path(WORKSPACE, 'Reference_Station_Readings_Queens/metadata/provenance_and_validation.json').read_text(encoding='utf-8'))
    expected = {}

    def find_hashes(value):
        if isinstance(value, dict):
            if 'sha256' in value and 'file' in value:
                expected[value['file']] = value['sha256']
            for item in value.values():
                find_hashes(item)
        elif isinstance(value, list):
            for item in value:
                find_hashes(item)
    find_hashes(source_manifest)
    all_rows, archives = ([], [])
    fields = None
    for year in [2023, 2024]:
        path = project_path(RAW, f'hourly_88101_{year}.zip')
        digest = sha256(path)
        assert path.name in expected and digest == expected[path.name], path.name
        count, retained = (0, [])
        with zipfile.ZipFile(path) as archive:
            members = [entry for entry in archive.infolist() if entry.filename.lower().endswith('.csv')]
            assert len(members) == 1
            with archive.open(members[0]) as binary:
                reader = csv.reader(io.TextIOWrapper(binary, encoding='utf-8-sig', newline=''))
                header = next(reader)
                assert header[:4] == ['State Code', 'County Code', 'Site Num', 'Parameter Code']
                if fields is None:
                    fields = header + ['Source File']
                assert fields == header + ['Source File']
                for values in reader:
                    count += 1
                    if values[:3] != ['34', '039', '0004']:
                        continue
                    assert len(values) == len(header) and values[3] == '88101'
                    retained.append({**dict(zip(header, values)), 'Source File': path.name})
        archives.append({'file': path.name, 'file_relative_to_workspace': str(path.relative_to(PROJECT_ROOT)), 'url': 'https://aqs.epa.gov/aqsweb/airdata/' + path.name, 'sha256': digest, 'bytes': path.stat().st_size, 'csv_member': members[0].filename, 'csv_crc32': f'{members[0].CRC:08x}', 'national_rows_scanned': count, 'station_rows': len(retained), 'full_member_read_CRC_verified': True, 'download_source': 'Previously downloaded EPA archive reused without alteration'})
        all_rows.extend(retained)
        print(json.dumps({'archive': path.name, 'national_rows': count, 'station_rows': len(retained), 'POC_method_counts': dict(Counter((r['POC'] + '/' + r['Method Code'] for r in retained)))}), flush=True)
    all_rows.sort(key=lambda row: (row['Date GMT'], row['Time GMT'], row['POC'], row['Method Code']))
    path = project_path(ROOT, 'sources/Elizabeth_Lab_all_hourly_methods_2023_2024.csv')
    write_csv(path, fields, all_rows)
    groups = defaultdict(list)
    for row in all_rows:
        groups[row['Source File'], row['POC'], row['Method Code'], row['Method Name'], row['Units of Measure']].append(row)
    instrument_audit = []
    for key, rows in sorted(groups.items()):
        stamps = [r['Date GMT'] + ' ' + r['Time GMT'] for r in rows]
        instrument_audit.append({'Source File': key[0], 'POC': key[1], 'Method Code': key[2], 'Method Name': key[3], 'Units of Measure': key[4], 'Rows': len(rows), 'First GMT': min(stamps), 'Last GMT': max(stamps), 'Unique GMT Hours': len(set(stamps))})
    write_csv(project_path(ROOT, 'metadata/observed_instruments_2023_2024.csv'), list(instrument_audit[0]), instrument_audit)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'station': '34-039-0004', 'parameter': '88101', 'archives': archives, 'all_methods_station_extract': {'file': str(path.relative_to(PROJECT_ROOT)), 'rows': len(all_rows), 'sha256': sha256(path)}, 'observed_instruments': instrument_audit}
    project_path(ROOT, 'metadata/extraction_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(instrument_audit, indent=2), flush=True)
if __name__ == '__main__':
    main()
