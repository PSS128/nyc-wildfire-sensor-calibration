"""Evaluate all eight Holder (2020), Table 6 PurpleAir smoke equations.

Run with the workspace Python 3.12 installation. Computation uses the standard
library; rendering the one-page report uses PyMuPDF. No models are fitted.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
OUT = project_path(ROOT, 'analysis')
RAW = project_path(WORKSPACE, 'Hojeily_Data/keystone_package_raw.csv')
NYC = ZoneInfo('America/New_York')
HOLDER_MODELS = [{'id': 'cf1', 'label': 'CF1', 'input': 'pm25_std', 'intercept': -3.21, 'pm': 0.51, 'T': 0.0, 'RH': 0.0, 'equation': '-3.21 + 0.51*C'}, {'id': 'cf1_t', 'label': 'CF1 + T', 'input': 'pm25_std', 'intercept': -9.43, 'pm': 0.51, 'T': 0.27, 'RH': 0.0, 'equation': '-9.43 + 0.51*C + 0.270*T'}, {'id': 'cf1_rh', 'label': 'CF1 + RH', 'input': 'pm25_std', 'intercept': 3.18, 'pm': 0.52, 'T': 0.0, 'RH': -0.216, 'equation': '3.18 + 0.52*C - 0.216*RH'}, {'id': 'cf1_t_rh', 'label': 'CF1 + T + RH', 'input': 'pm25_std', 'intercept': 3.27, 'pm': 0.52, 'T': -0.002, 'RH': -0.218, 'equation': '3.27 + 0.52*C - 0.002*T - 0.218*RH'}, {'id': 'atm', 'label': 'ATM', 'input': 'pm25_env', 'intercept': -7.96, 'pm': 0.79, 'T': 0.0, 'RH': 0.0, 'equation': '-7.96 + 0.79*A'}, {'id': 'atm_t', 'label': 'ATM + T', 'input': 'pm25_env', 'intercept': -16.06, 'pm': 0.79, 'T': 0.351, 'RH': 0.0, 'equation': '-16.06 + 0.79*A + 0.351*T'}, {'id': 'atm_rh', 'label': 'ATM + RH', 'input': 'pm25_env', 'intercept': -1.93, 'pm': 0.8, 'T': 0.0, 'RH': -0.206, 'equation': '-1.93 + 0.80*A - 0.206*RH'}, {'id': 'atm_t_rh', 'label': 'ATM + T + RH', 'input': 'pm25_env', 'intercept': -13.68, 'pm': 0.79, 'T': 0.3, 'RH': -0.041, 'equation': '-13.68 + 0.79*A + 0.300*T - 0.041*RH'}]
EVENTS = [('Fire 1', '2023-06-06', '2023-06-09', 'EPA_Reference_Fire_1_2023-06-06_to_2023-06-09_NYC', 96), ('Fire 2', '2023-06-28', '2023-06-30', 'EPA_Reference_Fire_2_2023-06-28_to_2023-06-30_NYC', 72)]

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    with path.open(newline='', encoding='utf-8') as f:
        reloaded = list(csv.DictReader(f))
    assert reloaded == [{k: str(v) for k, v in row.items()} for row in rows]

def metrics(c, y):
    assert len(c) == len(y) and len(y) > 1
    assert all((math.isfinite(v) for v in c + y))
    n = len(y)
    cm, ym = (math.fsum(c) / n, math.fsum(y) / n)
    error = [a - b for a, b in zip(c, y)]
    mae = math.fsum((abs(v) for v in error)) / n
    rmse = math.sqrt(math.fsum((v * v for v in error)) / n)
    mbe = math.fsum(error) / n
    sy = math.fsum(((v - ym) ** 2 for v in y))
    sc = math.fsum(((v - cm) ** 2 for v in c))
    cross = math.fsum(((a - cm) * (b - ym) for a, b in zip(c, y)))
    return {'n': n, 'reference_mean': ym, 'predicted_mean': cm, 'MAE': mae, 'RMSE': rmse, 'MBE': mbe, 'NMAE': mae / ym, 'NRMSE': rmse / ym, 'NMBE': mbe / ym, 'percent_bias': 100 * mbe / ym, 'NRMSE_percent': 100 * rmse / ym, 'regression_slope': cross / sy, 'regression_intercept': cm - cross / sy * ym, 'negative_hours': sum((v < 0 for v in c)), 'Pearson_r_squared': cross ** 2 / (sy * sc), 'coefficient_of_determination_R_squared': 1 - math.fsum((v * v for v in error)) / sy}

def source(path, url=None):
    return {'file_relative_to_workspace': path.relative_to(PROJECT_ROOT).as_posix(), 'sha256': sha256(path), 'url': url}

def prediction_column(spec):
    return 'PM25 Holder ' + spec['label']

def method_definitions():
    definitions = [{'id': 'raw_cf1', 'label': 'Raw CF1', 'method': 'Raw standard / CF1', 'column': 'PM25 raw standard CF1', 'input_field': 'pm25_std', 'uses_ambient_proxy': False}, {'id': 'raw_atm', 'label': 'Raw ATM', 'method': 'Raw atmospheric', 'column': 'PM25 raw atmospheric', 'input_field': 'pm25_env', 'uses_ambient_proxy': False}]
    for spec in HOLDER_MODELS:
        definitions.append({'id': spec['id'], 'label': spec['label'], 'method': 'Supplied PurpleAir correction' if spec['id'] == 'atm' else 'Holder ' + spec['label'], 'column': prediction_column(spec), 'input_field': spec['input'], 'uses_ambient_proxy': bool(spec['T'] or spec['RH'])})
    definitions.append({'id': 'hojeily', 'label': 'Hojeily hybrid', 'method': 'Previous Hojeily hybrid', 'column': 'PM25 previous Hojeily hybrid', 'input_field': 'pm25_sensor', 'uses_ambient_proxy': False})
    return definitions

def main():
    OUT.mkdir(exist_ok=True)
    raw = {}
    with RAW.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        fields = next(reader)
        for values in reader:
            stamp = datetime.fromisoformat(values[0]).astimezone(timezone.utc)
            assert stamp not in raw
            row = dict(zip(fields[2:], values[2:]))
            raw[stamp] = row
    raw_digest = hashlib.md5(RAW.read_bytes()).hexdigest()
    assert raw_digest == 'f74431fba1ea7093a01cdf4c2d64f469'
    old_report_path = project_path(WORKSPACE, 'Hojeily calibration/analysis/provenance_and_results.json')
    old = json.loads(old_report_path.read_text(encoding='utf-8'))
    input_sources = [source(RAW, 'https://zenodo.org/records/16989885/files/keystone_package_raw.csv?download=1'), source(old_report_path)]
    summaries, sensitivity, outputs, details = ([], [], [], [])
    for event, first, last, folder_name, expected in EVENTS:
        folder = project_path(project_path(WORKSPACE, 'Reference_Station_Readings_Queens'), folder_name)
        manifest_path = project_path(folder, 'metadata/provenance_and_validation.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected_hashes = manifest_hashes(manifest, folder)
        ref_path = project_path(folder, 'PM25_88101_Queens.csv')
        assert sha256(ref_path) == expected_hashes[ref_path.name]
        with ref_path.open(newline='', encoding='utf-8') as f:
            references = list(csv.DictReader(f))
        old_path = project_path(WORKSPACE, f"Hojeily calibration/analysis/{event.replace(' ', '_')}_PM25_calibrated_vs_EPA.csv")
        old_hash = next((a['sha256'] for a in old['outputs'] if a['file'].endswith(old_path.name)))
        assert sha256(old_path) == old_hash
        with old_path.open(newline='', encoding='utf-8') as f:
            previous = {datetime.fromisoformat(r['Datetime UTC']): r for r in csv.DictReader(f)}
        paired = []
        for ref in references:
            stamp = datetime.fromisoformat(ref['Date GMT'] + 'T' + ref['Time GMT']).replace(tzinfo=timezone.utc)
            local = stamp.astimezone(NYC)
            assert first <= local.date().isoformat() <= last
            assert (ref['State Code'], ref['County Code'], ref['Site Num'], ref['Parameter Code'], ref['POC'], ref['Method Code']) == ('36', '081', '0124', '88101', '24', '736')
            assert ref['Units of Measure'] == 'Micrograms/cubic meter (LC)'
            sensor = raw[stamp]
            atmospheric = float(sensor['pm25_env'])
            standard = float(sensor['pm25_std'])
            temperature = float(sensor['T_ambient'])
            humidity = float(sensor['RH_ambient'])
            assert all((math.isfinite(v) for v in [atmospheric, standard, temperature, humidity]))
            assert 0 <= humidity <= 100
            predictions = {spec['id']: spec['intercept'] + spec['pm'] * float(sensor[spec['input']]) + spec['T'] * temperature + spec['RH'] * humidity for spec in HOLDER_MODELS}
            corrected = predictions['atm']
            reference = float(ref['Sample Measurement'])
            prior = float(previous[stamp]['pm25_Hybrid'])
            assert math.isclose(reference, float(previous[stamp]['reference_concentration']), abs_tol=1e-12)
            paired.append({'Datetime UTC': stamp.isoformat(), 'Datetime NYC': local.isoformat(), 'Sensor Package': 'AQA2020', 'Input Field': 'pm25_env', 'PM25 raw atmospheric': atmospheric, 'PM25 corrected supplied equation': corrected, 'PM25 raw previous Hojeily input': float(sensor['pm25_sensor']), 'PM25 raw standard CF1': standard, 'Temperature ambient C': temperature, 'Relative humidity ambient percent': humidity, 'Meteorology basis': 'AQA2020 ambient proxy; not PurpleAir internal T/RH', 'PM25 previous Hojeily hybrid': prior, 'EPA reference PM25': reference, 'Units': 'ug/m3', 'Error raw atmospheric minus EPA': atmospheric - reference, 'Error supplied correction minus EPA': corrected - reference, 'Corrected value negative': corrected < 0, 'EPA POC': ref['POC'], 'EPA Method Code': ref['Method Code'], 'EPA Qualifier': ref['Qualifier'], 'EPA Source File': ref['Source File'], **{prediction_column(spec): predictions[spec['id']] for spec in HOLDER_MODELS}, **{'Error ' + spec['id'] + ' minus EPA': predictions[spec['id']] - reference for spec in HOLDER_MODELS}, **{spec['id'] + ' negative': predictions[spec['id']] < 0 for spec in HOLDER_MODELS}})
        assert len(paired) == expected
        assert len({r['Datetime UTC'] for r in paired}) == expected
        paired.sort(key=lambda r: r['Datetime UTC'])
        assert paired[0]['Datetime NYC'].startswith(first + 'T00:00')
        assert paired[-1]['Datetime NYC'].startswith(last + 'T23:00')
        y = [r['EPA reference PM25'] for r in paired]
        methods = method_definitions()
        current = []
        for method in methods:
            values = [r[method['column']] for r in paired]
            result = {'event': event, 'local_dates': first + ' to ' + last, 'method_id': method['id'], 'method': method['method'], 'label': method['label'], 'input_field': method['input_field'], 'uses_ambient_proxy': method['uses_ambient_proxy'], 'units': 'ug/m3', **metrics(values, y)}
            summaries.append(result)
            current.append(result)
        by_id = {r['method_id']: r for r in current}
        for basis, raw_basis in [('cf1', 'raw_cf1'), ('atm', 'raw_atm')]:
            assert math.isclose(by_id[basis]['Pearson_r_squared'], by_id[raw_basis]['Pearson_r_squared'], abs_tol=1e-12)
        prior_result = next((r for r in old['results'] if r['event'] == event and r['pollutant'] == 'PM25'))
        for key in ['MAE', 'RMSE', 'MBE', 'NMAE', 'NRMSE', 'NMBE', 'Pearson_r_squared', 'coefficient_of_determination_R_squared']:
            assert math.isclose(by_id['hojeily'][key], prior_result[key], rel_tol=1e-10, abs_tol=1e-09)
        original_path = project_path(folder, 'all_POCs/PM25_88101_Queens.csv')
        assert sha256(original_path) == expected_hashes['all_POCs/PM25_88101_Queens.csv']
        with original_path.open(newline='', encoding='utf-8') as f:
            originals = {r['Date GMT'] + ' ' + r['Time GMT']: float(r['Sample Measurement']) for r in csv.DictReader(f) if r['POC'] == '4' and r['Method Code'] == '236'}
        y_original = [originals[datetime.fromisoformat(r['Datetime UTC']).strftime('%Y-%m-%d %H:%M')] for r in paired]
        for method in methods:
            sensitivity.append({'event': event, 'method_id': method['id'], 'method': method['method'], 'reference_version': 'original POC 4 / method 236', **metrics([r[method['column']] for r in paired], y_original)})
        details.append({'event': event, 'expected_hours': expected, 'paired_hours': len(paired), 'negative_corrected_hours': sum((r['Corrected value negative'] for r in paired)), 'negative_hours_by_variant': {spec['id']: sum((r[spec['id'] + ' negative'] for r in paired)) for spec in HOLDER_MODELS}, 'minimum_corrected': min((r['PM25 corrected supplied equation'] for r in paired)), 'temperature_ambient_C_range': [min((r['Temperature ambient C'] for r in paired)), max((r['Temperature ambient C'] for r in paired))], 'relative_humidity_ambient_percent_range': [min((r['Relative humidity ambient percent'] for r in paired)), max((r['Relative humidity ambient percent'] for r in paired))], 'maximum_atmospheric_vs_previous_input_difference': max((abs(r['PM25 raw atmospheric'] - r['PM25 raw previous Hojeily input']) for r in paired)), 'reference_qualifier_counts': {q: sum((r['EPA Qualifier'] == q for r in paired)) for q in sorted({r['EPA Qualifier'] for r in paired})}})
        path = project_path(OUT, f"{event.replace(' ', '_')}_PM25_atmospheric_corrected_vs_EPA.csv")
        write_csv(path, paired)
        outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(paired), 'sha256': sha256(path)})
        input_sources.extend([source(manifest_path), source(ref_path), source(old_path), source(original_path)])
    write_csv(project_path(OUT, 'wildfire_error_metrics.csv'), summaries)
    write_csv(project_path(OUT, 'original_EPA_reference_sensitivity.csv'), sensitivity)
    write_csv(project_path(OUT, 'Holder_2020_published_coefficients.csv'), [{**spec, 'temperature_input_used': 'T_ambient' if spec['T'] else '', 'humidity_input_used': 'RH_ambient' if spec['RH'] else '', 'temperature_units': 'C', 'humidity_units': 'percent (0-100)', 'source': 'Holder et al. (2020), Table 6; doi:10.3390/s20174796'} for spec in HOLDER_MODELS])
    for name in ['wildfire_error_metrics.csv', 'original_EPA_reference_sensitivity.csv', 'Holder_2020_published_coefficients.csv']:
        outputs.append({'file': relative_key(project_path(OUT, name)), 'sha256': sha256(project_path(OUT, name))})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'equation_source': 'All eight PurpleAir smoke variants in Holder et al. (2020), Table 6', 'published_models': HOLDER_MODELS, 'methods': method_definitions(), 'input_device': 'AQA2020 Plantower PMS5003, not an independently supplied PurpleAir time series', 'input_basis': {'CF1': 'pm25_std', 'ATM': 'pm25_env', 'T': 'T_ambient (C)', 'RH': 'RH_ambient (percent, 0-100)'}, 'meteorology_substitution': 'Holder equations use sensor-reported PurpleAir internal temperature and RH; these are unavailable. AQA2020 ambient T/RH are explicitly substituted as exploratory proxies, not validated equivalents. No estimated PurpleAir temperature/RH offset was fabricated.', 'coefficient_fit': 'None; user selected application of published coefficients unchanged. Neither F1 nor F2 used for training or coefficient selection.', 'negative_value_policy': 'Retained unchanged and flagged for all variants; no zero floor', 'timezone': 'America/New_York', 'reference': 'Queens College 36-081-0124; PM2.5 POC 24 / method 736, corrected T640', 'details': details, 'metric_definitions': {'e': 'prediction minus paired EPA reference', 'MAE': 'mean(abs(e))', 'RMSE': 'sqrt(mean(e^2))', 'MBE': 'mean(e)', 'NMAE': 'MAE/mean(reference)', 'NRMSE': 'RMSE/mean(reference)', 'NMBE': 'MBE/mean(reference)', 'percent_bias': '100*NMBE', 'Pearson_r_squared': 'corr(prediction, reference)^2', 'coefficient_of_determination_R_squared': '1 - sum(e^2)/sum((reference - mean(reference))^2)'}, 'results': summaries, 'original_reference_sensitivity': sensitivity, 'sources': input_sources, 'outputs': outputs, 'citations': {'Holder_2020': 'https://doi.org/10.3390/s20174796', 'equation_application_atmospheric_input': 'https://doi.org/10.1175/JTECH-D-20-0162.1', 'raw_data': 'https://zenodo.org/records/16989885', 'metric_correction': 'https://doi.org/10.1021/acsestair.6c00297', 'EPA_hourly': 'https://aqs.epa.gov/aqsweb/airdata/download_files.html'}, 'limitations': ['Cross-device application of PurpleAir-specific equations to AQA2020; actual PurpleAir performance is not established', 'All six variants with T and/or RH substitute ambient measurements for unavailable PurpleAir internal measurements; interpret these scores as exploratory', 'No paired PurpleAir A/B channels are available, so PurpleAir channel quality control cannot be performed', 'ATM and CF1 variants retain their corresponding raw output basis; no double calibration', 'Current EPA corrected reference may differ from the historical paper extraction', 'Only PM2.5 is corrected; these equations do not calibrate ozone or NO2', "F1 exceeds the reference concentration range of Holder's field data (maximum 295 ug/m3); extrapolation is unvalidated"]}
    report['sources'].extend([source(Path(__file__).resolve()), source(project_path(ROOT, 'make_one_page_report.py'))])
    report['metric_definitions'].update({'NRMSE_percent': '100*RMSE/mean(reference)', 'regression_slope': 'OLS slope b in prediction = a + b*EPA_reference; diagnostic only, not a refit of the correction', 'regression_intercept': 'OLS intercept a in prediction = a + b*EPA_reference; ug/m3', 'negative_hours': 'count of predictions below zero, retained in all metrics'})
    project_path(OUT, 'provenance_and_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'details': details, 'scores': [{k: r[k] for k in ['event', 'label', 'n', 'MAE', 'RMSE', 'MBE', 'NMAE']} for r in summaries]}, indent=2))
    from make_one_page_report import main as make_report
    make_report()
if __name__ == '__main__':
    main()
