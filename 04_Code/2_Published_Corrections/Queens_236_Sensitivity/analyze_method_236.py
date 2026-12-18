"""Re-evaluate the existing wildfire estimates against EPA method 236 / POC 4.

Preserve the sensor estimates, published coefficients and F1/F2 hours. Only the
EPA benchmark and quantities that depend on it change. No models are fitted.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import csv
import importlib.util
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
SMOKE = project_path(WORKSPACE, 'PurpleAir atmospheric calibration')
OUT = project_path(ROOT, 'analysis')
REFERENCES = project_path(ROOT, 'reference_data')
spec = importlib.util.spec_from_file_location('original_smoke_analysis', project_path(SMOKE, 'analyze_purpleair.py'))
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def stamp_of_reference(row):
    return datetime.fromisoformat(row['Date GMT'] + 'T' + row['Time GMT']).replace(tzinfo=timezone.utc)

def artifact(path, rows=None):
    result = {'file': path.relative_to(PROJECT_ROOT).as_posix(), 'sha256': helper.sha256(path)}
    if rows is not None:
        result['rows'] = rows
    return result

def main():
    OUT.mkdir(exist_ok=True)
    REFERENCES.mkdir(exist_ok=True)
    parent_path = project_path(SMOKE, 'analysis/provenance_and_results.json')
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    for item in parent['sources']:
        assert helper.sha256(project_path(WORKSPACE, item['file_relative_to_workspace'])) == item['sha256']
    for item in parent['outputs']:
        assert helper.sha256(project_path(SMOKE, item['file'])) == item['sha256']
    original_pdf = project_path(SMOKE, 'PurpleAir_atmospheric_wildfire_one_page.pdf')
    unchanged = [helper.source(original_pdf), helper.source(parent_path)]
    unchanged.extend((helper.source(project_path(SMOKE, item['file'])) for item in parent['outputs']))
    sources = [helper.source(parent_path), helper.source(original_pdf), helper.source(Path(__file__).resolve()), helper.source(project_path(ROOT, 'make_one_page_report.py')), helper.source(project_path(SMOKE, 'analyze_purpleair.py'))]
    methods = parent['methods']
    summaries, comparison, outputs, details = ([], [], [], [])
    for event, first, last, folder_name, expected_count in helper.EVENTS:
        event_file = event.replace(' ', '_')
        folder = project_path(project_path(WORKSPACE, 'Reference_Station_Readings_Queens'), folder_name)
        all_pocs_path = project_path(folder, 'all_POCs/PM25_88101_Queens.csv')
        manifest_path = project_path(folder, 'metadata/provenance_and_validation.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected_hash = next((r['sha256'] for r in manifest['outputs'] if r['file'].replace('\\', '/') == relative_key(all_pocs_path)))
        assert helper.sha256(all_pocs_path) == expected_hash
        references = [r for r in read_csv(all_pocs_path) if r['Method Code'] == '236']
        assert len(references) == expected_count
        for ref in references:
            assert (ref['State Code'], ref['County Code'], ref['Site Num'], ref['Parameter Code'], ref['POC']) == ('36', '081', '0124', '88101', '4')
            assert ref['Units of Measure'] == 'Micrograms/cubic meter (LC)'
        refs = {stamp_of_reference(row): row for row in references}
        assert len(refs) == expected_count, 'Multiple method-236 observations at an hour; do not average'
        source_pairs = project_path(SMOKE, f'analysis/{event_file}_PM25_atmospheric_corrected_vs_EPA.csv')
        previous = read_csv(source_pairs)
        assert len(previous) == expected_count
        assert {datetime.fromisoformat(r['Datetime UTC']) for r in previous} == set(refs)
        paired = []
        for old in previous:
            stamp = datetime.fromisoformat(old['Datetime UTC'])
            local = stamp.astimezone(ZoneInfo('America/New_York'))
            assert first <= local.date().isoformat() <= last
            ref = refs[stamp]
            reference = float(ref['Sample Measurement'])
            reference_736 = float(old['EPA reference PM25'])
            row = {key: value for key, value in old.items() if not key.startswith('Error ')}
            row.update({'EPA reference PM25': ref['Sample Measurement'], 'EPA POC': ref['POC'], 'EPA Method Code': ref['Method Code'], 'EPA Qualifier': ref['Qualifier'], 'EPA Source File': ref['Source File'], 'EPA Method Name': ref['Method Name'], 'EPA State Code': ref['State Code'], 'EPA County Code': ref['County Code'], 'EPA Site Num': ref['Site Num'], 'EPA Parameter Code': ref['Parameter Code'], 'EPA Date GMT': ref['Date GMT'], 'EPA Time GMT': ref['Time GMT'], 'EPA method 736 reference PM25': old['EPA reference PM25'], 'EPA 236 minus 736 reference PM25': reference - reference_736})
            for method in methods:
                assert row[method['column']] == old[method['column']]
                row['Error ' + method['id'] + ' minus EPA 236'] = float(row[method['column']]) - reference
            paired.append(row)
        target = [float(r['EPA reference PM25']) for r in paired]
        target_736 = [float(r['EPA method 736 reference PM25']) for r in paired]
        for method in methods:
            prediction = [float(r[method['column']]) for r in paired]
            values = helper.metrics(prediction, target)
            result = {'event': event, 'local_dates': first + ' to ' + last, 'method_id': method['id'], 'method': method['method'], 'label': method['label'], 'input_field': method['input_field'], 'uses_ambient_proxy': method['uses_ambient_proxy'], 'reference_POC': '4', 'reference_method_code': '236', 'units': 'ug/m3', **values}
            summaries.append(result)
            sensitivity = next((r for r in parent['original_reference_sensitivity'] if r['event'] == event and r['method_id'] == method['id']))
            prior = next((r for r in parent['results'] if r['event'] == event and r['method_id'] == method['id']))
            for key, value in values.items():
                assert math.isclose(value, sensitivity[key], rel_tol=1e-12, abs_tol=1e-10), (event, method['id'], key)
            assert values['n'] == prior['n'] and values['predicted_mean'] == prior['predicted_mean']
            assert values['negative_hours'] == prior['negative_hours']
            comparison.append({'event': event, 'method_id': method['id'], 'method': method['label'], 'n': expected_count, **{f'{key}_{version}': r[key] for key in ['reference_mean', 'MAE', 'RMSE', 'MBE', 'NMAE', 'NRMSE_percent', 'percent_bias', 'Pearson_r_squared', 'coefficient_of_determination_R_squared', 'regression_slope', 'regression_intercept'] for version, r in [('236', result), ('736', prior)]}, 'MAE_236_minus_736': result['MAE'] - prior['MAE'], 'RMSE_236_minus_736': result['RMSE'] - prior['RMSE']})
        path = project_path(OUT, f'{event_file}_PM25_method_236_vs_EPA.csv')
        helper.write_csv(path, paired)
        outputs.append(artifact(path, len(paired)))
        reference_path = project_path(REFERENCES, f'{event_file}_PM25_88101_Queens_POC4_method236.csv')
        helper.write_csv(reference_path, [refs[datetime.fromisoformat(row['Datetime UTC'])] for row in paired])
        outputs.append(artifact(reference_path, len(references)))
        details.append({'event': event, 'local_dates': first + ' to ' + last, 'paired_hours': len(paired), 'reference_POC': '4', 'reference_method_code': '236', 'reference_mean_236': sum(target) / len(target), 'reference_mean_736': sum(target_736) / len(target_736), 'reference_range_236': [min(target), max(target)], 'reference_qualifiers': {q: sum((r['EPA Qualifier'] == q for r in paired)) for q in sorted({r['EPA Qualifier'] for r in paired})}, 'predictions_identical_to_736_comparison': True})
        sources.extend([helper.source(all_pocs_path), helper.source(manifest_path), helper.source(source_pairs)])
    for name, rows in [('wildfire_error_metrics.csv', summaries), ('method_236_vs_736_comparison.csv', comparison)]:
        path = project_path(OUT, name)
        helper.write_csv(path, rows)
        outputs.append(artifact(path, len(rows)))
    catalog_path = project_path(OUT, 'Holder_2020_published_coefficients.csv')
    original_catalog = project_path(SMOKE, 'analysis/Holder_2020_published_coefficients.csv')
    shutil.copyfile(original_catalog, catalog_path)
    outputs.append(artifact(catalog_path, 8))
    sources.append(helper.source(original_catalog))
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'reference': 'Queens College 36-081-0124; PM2.5 original T640 POC 4 / method 236', 'reference_selection': 'Select method 236 in the all-POC EPA extract, verify POC 4 and a unique observation per hour; no averaging', 'calibration_source': parent['equation_source'], 'published_models': parent['published_models'], 'methods': methods, 'input_device': parent['input_device'], 'input_basis': parent['input_basis'], 'coefficient_fit': 'None; sensor predictions are identical to the existing method-736 smoke-calibration report', 'meteorology_substitution': parent['meteorology_substitution'], 'negative_value_policy': parent['negative_value_policy'], 'timezone': 'America/New_York', 'metric_definitions': parent['metric_definitions'], 'results': summaries, 'details': details, 'method_236_vs_736_comparison': comparison, 'sources': sources, 'upstream_sources': parent['sources'], 'outputs': outputs, 'unchanged_original_artifacts': unchanged, 'citations': parent['citations'], 'limitations': ['Method 236 is the original T640 data stream; the earlier report uses corrected method 736', 'Changing the benchmark does not retrain Holder or Hojeily models or reconstruct a historical study reference', *parent['limitations']]}
    project_path(OUT, 'provenance_and_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    from make_one_page_report import main as make_report
    make_report()
    for item in unchanged:
        assert helper.sha256(project_path(WORKSPACE, item['file_relative_to_workspace'])) == item['sha256']
    print(json.dumps({'details': details, 'MAE': [{'event': r['event'], 'method': r['label'], 'MAE': r['MAE']} for r in summaries]}, indent=2))
if __name__ == '__main__':
    main()
