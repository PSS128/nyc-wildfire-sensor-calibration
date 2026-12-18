"""Apply Holder Table S3 ambient calibrations to the same F1/F2 smoke hours.

No fitting. Existing smoke results are read and checked, never overwritten.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from analyze_purpleair import EVENTS, metrics, sha256, source, write_csv
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
OUT = project_path(ROOT, 'ambient_analysis')
SUPPLEMENT = project_path(ROOT, 'sources/Holder_2020_supplement.pdf')
SUPPLEMENT_URL = 'https://mdpi-res.com/d_attachment/sensors/sensors-20-04796/article_deploy/sensors-20-04796-s001.pdf?version=1598492359'
MODELS = [{'id': 'cf1', 'label': 'CF1', 'input': 'pm25_std', 'intercept': 1.79, 'pm': 0.53, 'T': 0.0, 'RH': 0.0, 'equation': '1.79 + 0.53*C'}, {'id': 'cf1_t', 'label': 'CF1 + T', 'input': 'pm25_std', 'intercept': 2.26, 'pm': 0.54, 'T': -0.042, 'RH': 0.0, 'equation': '2.26 + 0.54*C - 0.042*T'}, {'id': 'cf1_rh', 'label': 'CF1 + RH', 'input': 'pm25_std', 'intercept': 0.43, 'pm': 0.51, 'T': 0.0, 'RH': 0.021, 'equation': '0.43 + 0.51*C + 0.021*RH'}, {'id': 'cf1_t_rh', 'label': 'CF1 + T + RH', 'input': 'pm25_std', 'intercept': 0.93, 'pm': 0.52, 'T': -0.038, 'RH': 0.02, 'equation': '0.93 + 0.52*C - 0.038*T + 0.020*RH'}, {'id': 'atm', 'label': 'ATM', 'input': 'pm25_env', 'intercept': 1.74, 'pm': 0.53, 'T': 0.0, 'RH': 0.0, 'equation': '1.74 + 0.53*A'}, {'id': 'atm_t', 'label': 'ATM + T', 'input': 'pm25_env', 'intercept': 2.08, 'pm': 0.54, 'T': -0.03, 'RH': 0.0, 'equation': '2.08 + 0.54*A - 0.030*T'}, {'id': 'atm_rh', 'label': 'ATM + RH', 'input': 'pm25_env', 'intercept': 0.44, 'pm': 0.52, 'T': 0.0, 'RH': 0.02, 'equation': '0.44 + 0.52*A + 0.020*RH'}, {'id': 'atm_t_rh', 'label': 'ATM + T + RH', 'input': 'pm25_env', 'intercept': 0.8, 'pm': 0.52, 'T': -0.027, 'RH': 0.02, 'equation': '0.80 + 0.52*A - 0.027*T + 0.020*RH'}]

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def main():
    OUT.mkdir(exist_ok=True)
    parent_path = project_path(ROOT, 'analysis/provenance_and_results.json')
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    for item in parent['sources']:
        assert sha256(project_path(WORKSPACE, item['file_relative_to_workspace'])) == item['sha256']
    for item in parent['outputs']:
        assert sha256(project_path(ROOT, item['file'])) == item['sha256']
    unchanged = {str(project_path(ROOT, item['file'])): item['sha256'] for item in parent['outputs']}
    smoke_pdf = project_path(ROOT, 'PurpleAir_atmospheric_wildfire_one_page.pdf')
    unchanged[str(smoke_pdf)] = sha256(smoke_pdf)
    source_files = [source(parent_path), source(SUPPLEMENT, SUPPLEMENT_URL), source(Path(__file__).resolve()), source(project_path(ROOT, 'make_ambient_one_page_report.py')), source(project_path(ROOT, 'analyze_purpleair.py'))]
    methods = [dict(m) for m in parent['methods'] if m['id'] in ['raw_cf1', 'raw_atm']]
    methods.extend(({'id': spec['id'], 'label': spec['label'], 'method': 'Holder ambient ' + spec['label'], 'column': 'PM25 Holder ambient ' + spec['label'], 'input_field': spec['input'], 'uses_ambient_proxy': bool(spec['T'] or spec['RH'])} for spec in MODELS))
    methods.append(dict(next((m for m in parent['methods'] if m['id'] == 'hojeily'))))
    scores, sensitivity, comparison, outputs, details = ([], [], [], [], [])
    for event, first, last, folder_name, count in EVENTS:
        pair_path = project_path(ROOT, f"analysis/{event.replace(' ', '_')}_PM25_atmospheric_corrected_vs_EPA.csv")
        original = read_csv(pair_path)
        assert len(original) == count
        paired = []
        for row in original:
            stamp = datetime.fromisoformat(row['Datetime UTC'])
            local = stamp.astimezone(ZoneInfo('America/New_York'))
            assert first <= local.date().isoformat() <= last
            assert (row['EPA POC'], row['EPA Method Code']) == ('24', '736')
            cf1, atm, t, rh, y = [float(row[key]) for key in ['PM25 raw standard CF1', 'PM25 raw atmospheric', 'Temperature ambient C', 'Relative humidity ambient percent', 'EPA reference PM25']]
            assert all((math.isfinite(v) for v in [cf1, atm, t, rh, y]))
            new = {key: row[key] for key in ['Datetime UTC', 'Datetime NYC', 'Sensor Package', 'PM25 raw standard CF1', 'PM25 raw atmospheric', 'Temperature ambient C', 'Relative humidity ambient percent', 'Meteorology basis', 'PM25 previous Hojeily hybrid', 'EPA reference PM25', 'Units', 'EPA POC', 'EPA Method Code', 'EPA Qualifier', 'EPA Source File']}
            for spec in MODELS:
                pm = cf1 if spec['input'] == 'pm25_std' else atm
                value = spec['intercept'] + spec['pm'] * pm + spec['T'] * t + spec['RH'] * rh
                new['PM25 Holder ambient ' + spec['label']] = value
                new['Error ambient ' + spec['id'] + ' minus EPA'] = value - y
                new['Ambient ' + spec['id'] + ' negative'] = value < 0
            paired.append(new)
        target = [float(r['EPA reference PM25']) for r in paired]
        ref_folder = project_path(project_path(WORKSPACE, 'Reference_Station_Readings_Queens'), folder_name)
        original_reference_path = project_path(ref_folder, 'all_POCs/PM25_88101_Queens.csv')
        old_reference = {r['Date GMT'] + ' ' + r['Time GMT']: float(r['Sample Measurement']) for r in read_csv(original_reference_path) if r['POC'] == '4' and r['Method Code'] == '236'}
        old_target = [old_reference[datetime.fromisoformat(r['Datetime UTC']).strftime('%Y-%m-%d %H:%M')] for r in paired]
        for method in methods:
            predicted = [float(r[method['column']]) for r in paired]
            result = {'event': event, 'local_dates': first + ' to ' + last, 'method_id': method['id'], 'method': method['method'], 'label': method['label'], 'input_field': method['input_field'], 'uses_ambient_proxy': method['uses_ambient_proxy'], 'units': 'ug/m3', **metrics(predicted, target)}
            scores.append(result)
            sensitivity.append({'event': event, 'method_id': method['id'], 'method': method['method'], 'reference_version': 'original POC 4 / method 236', **metrics(predicted, old_target)})
            smoke = next((r for r in parent['results'] if r['event'] == event and r['method_id'] == method['id']))
            if method['id'] in ['raw_cf1', 'raw_atm', 'hojeily']:
                for key in metrics(predicted, target):
                    assert math.isclose(result[key], smoke[key], rel_tol=1e-12, abs_tol=1e-10)
            else:
                comparison.append({'event': event, 'variant': method['label'], 'n': count, 'ambient_MAE': result['MAE'], 'smoke_MAE': smoke['MAE'], 'ambient_minus_smoke_MAE': result['MAE'] - smoke['MAE'], 'ambient_RMSE': result['RMSE'], 'smoke_RMSE': smoke['RMSE'], 'ambient_MBE': result['MBE'], 'smoke_MBE': smoke['MBE']})
        paired_path = project_path(OUT, f"{event.replace(' ', '_')}_PM25_ambient_calibrated_vs_EPA.csv")
        write_csv(paired_path, paired)
        outputs.append({'file': paired_path.relative_to(PROJECT_ROOT).as_posix(), 'rows': count, 'sha256': sha256(paired_path)})
        details.append({'event': event, 'paired_hours': count, 'evaluation_data': 'smoke-impacted wildfire window', 'EPA_range': [min(target), max(target)], 'hours_above_AIRS_ambient_reference_max_102_6': sum((v > 102.6 for v in target))})
        source_files.extend([source(pair_path), source(original_reference_path)])
    catalog = [{**spec, 'temperature_input_used': 'T_ambient' if spec['T'] else '', 'humidity_input_used': 'RH_ambient' if spec['RH'] else '', 'temperature_units': 'C', 'humidity_units': 'percent (0-100)', 'source': 'Holder et al. (2020), supplement Table S3', 'source_url': SUPPLEMENT_URL} for spec in MODELS]
    for name, rows in [('wildfire_error_metrics.csv', scores), ('original_EPA_reference_sensitivity.csv', sensitivity), ('ambient_vs_smoke_error_comparison.csv', comparison), ('Holder_2020_ambient_coefficients.csv', catalog)]:
        path = project_path(OUT, name)
        write_csv(path, rows)
        outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(rows), 'sha256': sha256(path)})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'calibration_source': 'Holder et al. (2020), AIRS ambient calibration, supplement Table S3', 'evaluation_data': 'The same smoke-impacted F1 and F2 windows as the smoke-calibration report; not normal/background evaluation data', 'coefficient_fit': 'None: all eight published ambient equations applied unchanged; diagnostic regressions do not refit corrections', 'published_models': MODELS, 'methods': methods, 'results': scores, 'details': details, 'meteorology_substitution': parent['meteorology_substitution'], 'metric_definitions': parent['metric_definitions'], 'original_reference_sensitivity': sensitivity, 'ambient_vs_smoke_comparison': comparison, 'sources': source_files, 'upstream_sources': parent['sources'], 'outputs': outputs, 'unchanged_smoke_artifacts': [{'file': str(Path(p).relative_to(PROJECT_ROOT)), 'sha256': h} for p, h in unchanged.items()], 'limitations': ['PurpleAir equations are transferred to AQA2020; no measured PurpleAir time series is available', 'Six T/RH variants substitute AQA2020 ambient meteorology for PurpleAir internal meteorology', 'AIRS ambient reference PM2.5 range was 0.5-102.6 ug/m3 (Table S2); smoke-event extrapolation is unvalidated', 'All negative predictions and EPA fire qualifiers are retained; no zero floor or interpolation', 'Published table coefficients are rounded; original full-precision model objects were not supplied']}
    project_path(OUT, 'provenance_and_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    from make_ambient_one_page_report import main as make_report
    make_report()
    for path, expected_digest in unchanged.items():
        assert sha256(Path(path)) == expected_digest
    print(json.dumps({'details': details, 'MAE': [{'event': r['event'], 'method': r['label'], 'MAE': r['MAE']} for r in scores]}, indent=2))
if __name__ == '__main__':
    main()
