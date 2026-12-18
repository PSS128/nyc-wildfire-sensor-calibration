"""Independently verify exported predictions, metrics and one-page report."""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import hashlib
import json
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo
import fitz
import numpy as np
from pypdf import PdfReader
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
OUT = project_path(ROOT, 'analysis')
EXPECTED = {'cf1': ('-3.21', '.51', '0', '0'), 'cf1_t': ('-9.43', '.51', '.270', '0'), 'cf1_rh': ('3.18', '.52', '0', '-.216'), 'cf1_t_rh': ('3.27', '.52', '-.002', '-.218'), 'atm': ('-7.96', '.79', '0', '0'), 'atm_t': ('-16.06', '.79', '.351', '0'), 'atm_rh': ('-1.93', '.80', '0', '-.206'), 'atm_t_rh': ('-13.68', '.79', '.300', '-.041')}

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def independent_metrics(prediction, reference):
    p, y = (np.asarray(prediction, dtype=float), np.asarray(reference, dtype=float))
    assert np.isfinite(p).all() and np.isfinite(y).all()
    error = p - y
    mae, rmse, mbe = (np.mean(np.abs(error)), np.sqrt(np.mean(error ** 2)), np.mean(error))
    slope, intercept = np.linalg.lstsq(np.column_stack([y, np.ones(len(y))]), p, rcond=None)[0]
    return {'n': len(y), 'reference_mean': y.mean(), 'predicted_mean': p.mean(), 'MAE': mae, 'RMSE': rmse, 'MBE': mbe, 'NMAE': mae / y.mean(), 'NRMSE': rmse / y.mean(), 'NMBE': mbe / y.mean(), 'percent_bias': 100 * mbe / y.mean(), 'NRMSE_percent': 100 * rmse / y.mean(), 'regression_slope': slope, 'regression_intercept': intercept, 'negative_hours': int(np.count_nonzero(p < 0)), 'Pearson_r_squared': np.corrcoef(p, y)[0, 1] ** 2, 'coefficient_of_determination_R_squared': 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)}

def main():
    report = json.loads(project_path(OUT, 'provenance_and_results.json').read_text(encoding='utf-8'))
    for source in report['sources']:
        assert digest(project_path(WORKSPACE, source['file_relative_to_workspace'])) == source['sha256']
    for output in report['outputs']:
        assert digest(project_path(ROOT, output['file'])) == output['sha256']
    with project_path(WORKSPACE, 'Hojeily_Data/keystone_package_raw.csv').open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        raw = {datetime.fromisoformat(row[0]): dict(zip(header[2:], row[2:])) for row in reader}
    catalog = {r['id']: r for r in read_csv(project_path(OUT, 'Holder_2020_published_coefficients.csv'))}
    assert set(catalog) == set(EXPECTED)
    for model_id, coefficients in EXPECTED.items():
        assert [Decimal(catalog[model_id][key]) for key in ['intercept', 'pm', 'T', 'RH']] == list(map(Decimal, coefficients))
    scores = read_csv(project_path(OUT, 'wildfire_error_metrics.csv'))
    sensitivity = read_csv(project_path(OUT, 'original_EPA_reference_sensitivity.csv'))
    assert len(scores) == len(sensitivity) == 22
    old = json.loads((sorted(project_path(ROOT, 'previous_atmospheric_only').iterdir())[-1] / 'analysis/provenance_and_results.json').read_text(encoding='utf-8'))
    validations = []
    for event, count, first, last, folder in [('Fire 1', 96, '2023-06-06', '2023-06-09', 'EPA_Reference_Fire_1_2023-06-06_to_2023-06-09_NYC'), ('Fire 2', 72, '2023-06-28', '2023-06-30', 'EPA_Reference_Fire_2_2023-06-28_to_2023-06-30_NYC')]:
        paired = read_csv(project_path(OUT, f"{event.replace(' ', '_')}_PM25_atmospheric_corrected_vs_EPA.csv"))
        timestamps = [datetime.fromisoformat(row['Datetime UTC']) for row in paired]
        assert len(set(timestamps)) == len(paired) == count
        assert all((b - a == timedelta(hours=1) for a, b in zip(timestamps, timestamps[1:])))
        for timestamp in timestamps:
            assert first <= timestamp.astimezone(ZoneInfo('America/New_York')).date().isoformat() <= last
        reference_folder = project_path(project_path(WORKSPACE, 'Reference_Station_Readings_Queens'), folder)
        references = {r['Date GMT'] + ' ' + r['Time GMT']: r for r in read_csv(project_path(reference_folder, 'PM25_88101_Queens.csv'))}
        originals = {r['Date GMT'] + ' ' + r['Time GMT']: float(r['Sample Measurement']) for r in read_csv(project_path(reference_folder, 'all_POCs/PM25_88101_Queens.csv')) if r['POC'] == '4' and r['Method Code'] == '236'}
        for row, stamp in zip(paired, timestamps):
            input_row = raw[stamp]
            ref = references[stamp.strftime('%Y-%m-%d %H:%M')]
            assert (ref['POC'], ref['Method Code']) == ('24', '736')
            assert float(ref['Sample Measurement']) == float(row['EPA reference PM25'])
            for output_field, input_field in [('PM25 raw standard CF1', 'pm25_std'), ('PM25 raw atmospheric', 'pm25_env'), ('Temperature ambient C', 'T_ambient'), ('Relative humidity ambient percent', 'RH_ambient')]:
                assert float(row[output_field]) == float(input_row[input_field])
            for model_id, coefficient_strings in EXPECTED.items():
                intercept, pm, t, rh = map(Decimal, coefficient_strings)
                field = 'pm25_std' if model_id.startswith('cf1') else 'pm25_env'
                expected = intercept + pm * Decimal(input_row[field]) + t * Decimal(input_row['T_ambient']) + rh * Decimal(input_row['RH_ambient'])
                calculated = float(row['PM25 Holder ' + catalog[model_id]['label']])
                assert abs(calculated - float(expected)) < 1e-10
                assert (row[model_id + ' negative'] == 'True') == (expected < 0)
                assert abs(float(row['Error ' + model_id + ' minus EPA']) - (calculated - float(row['EPA reference PM25']))) < 1e-10
        y = [float(r['EPA reference PM25']) for r in paired]
        y_original = [originals[stamp.strftime('%Y-%m-%d %H:%M')] for stamp in timestamps]
        for method in report['methods']:
            predicted = [float(r[method['column']]) for r in paired]
            for table, target in [(scores, y), (sensitivity, y_original)]:
                saved = next((r for r in table if r['event'] == event and r['method_id'] == method['id']))
                for key, value in independent_metrics(predicted, target).items():
                    assert np.isclose(float(saved[key]), value, atol=1e-10, rtol=1e-10), (event, method['id'], key)
        for previous in [r for r in old['results'] if r['event'] == event]:
            now = next((r for r in scores if r['event'] == event and r['method'] == previous['method']))
            for key in set(independent_metrics(y, y)) & set(previous):
                assert np.isclose(float(now[key]), previous[key], atol=1e-10, rtol=1e-10)
        validations.append({'event': event, 'paired_hours': count, 'published_variants': 8, 'decimal_predictions_checked': 8 * count, 'metric_sets_checked': 22, 'previous_results_unchanged': True, 'UTC_NYC_dates_and_reference_identity_checked': True})
    pdf_path = project_path(ROOT, 'PurpleAir_atmospheric_wildfire_one_page.pdf')
    pdf = PdfReader(pdf_path)
    assert len(pdf.pages) == 1
    text = pdf.pages[0].extract_text()
    for phrase in ['96 paired hours', '72 paired hours', 'no fitting or training', 'ambient', 'internal', 'CF1 + T + RH*', 'ATM + T + RH*', 'Raw ATM', 'Hojeily hybrid']:
        assert phrase in text
    from make_one_page_report import TABLE_METRICS, PAGE_WIDTH, PAGE_HEIGHT, MARGIN
    lines = [line.strip().split() for line in text.splitlines()]
    for event_index, event in enumerate(['Fire 1', 'Fire 2']):
        for method in report['methods']:
            saved = next((row for row in scores if row['event'] == event and row['method_id'] == method['id']))
            label = method['label'] + ('*' if method['uses_ambient_proxy'] else '')
            expected_line = label.split() + [f'{float(saved[key]):.{decimals}f}' for _, key, decimals in TABLE_METRICS]
            matching = [line for line in lines if line[:len(label.split())] == label.split()]
            assert expected_line in matching, (event, label, expected_line)
    with fitz.open(pdf_path) as document:
        assert tuple(document[0].rect)[2:] == (PAGE_WIDTH, PAGE_HEIGHT)
        for block in document[0].get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    x0, y0, x1, y1 = span['bbox']
                    assert MARGIN - 1 <= x0 < x1 <= PAGE_WIDTH - MARGIN + 1 and 12 <= y0 < y1 < PAGE_HEIGHT - 15
    final = {'report_pages': 1, 'pdf_sha256': digest(pdf_path), 'equation_and_metric_checks': validations, 'published_coefficients_verified_against_primary_Table_6': True, 'input_and_output_hashes_verified': True, 'all_report_text_within_page_bounds': True, 'ambient_proxy_and_cross_device_scope_disclosed': True, 'coefficient_fitting': 'none', 'diagnostic_slope_intercept_verified_by_independent_least_squares': True, 'all_22_PDF_rows_match_full_precision_metrics': True, 'page_orientation': 'landscape'}
    project_path(OUT, 'final_validation.json').write_text(json.dumps(final, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(final, indent=2))
if __name__ == '__main__':
    main()
