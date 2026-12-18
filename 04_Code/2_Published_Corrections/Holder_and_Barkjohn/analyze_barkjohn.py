"""Add published Barkjohn 2021/2022 corrections to both Holder comparisons.

The F1/F2 observations, EPA method-736 benchmark and earlier predictions remain
fixed. Ambient RH is explicitly substituted for unavailable PurpleAir RH.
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
from analyze_purpleair import EVENTS, metrics, sha256, source, write_csv
ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
OUT = project_path(ROOT, 'barkjohn_analysis')
PAPERS = [(project_path(ROOT, 'sources/Barkjohn/Barkjohn_2021_US_wide.pdf'), 'https://amt.copernicus.org/articles/14/4617/2021/amt-14-4617-2021.pdf'), (project_path(ROOT, 'sources/Barkjohn/Barkjohn_2022_extreme_smoke.pdf'), 'https://mdpi-res.com/d_attachment/sensors/sensors-22-09669/article_deploy/sensors-22-09669.pdf')]
BARKJOHN_METHODS = [{'id': 'barkjohn_2021', 'label': 'Barkjohn 2021', 'method': 'Barkjohn 2021 US-wide correction', 'column': 'PM25 Barkjohn 2021', 'input_field': 'pm25_std + RH_ambient proxy', 'uses_ambient_proxy': True}, {'id': 'barkjohn_2022', 'label': 'Barkjohn 2022', 'method': 'Barkjohn 2022 extended wildfire correction', 'column': 'PM25 Barkjohn 2022', 'input_field': 'pm25_std + RH_ambient proxy', 'uses_ambient_proxy': True}]
EQUATIONS = [{'model': 'Barkjohn 2021', 'condition': 'all CF1', 'equation': 'L = 0.524*C - 0.0862*RH + 5.75', 'source': '2021 Eq. 10', 'url': 'https://doi.org/10.5194/amt-14-4617-2021'}, {'model': 'Barkjohn 2022', 'condition': 'C < 570', 'equation': 'L = 0.524*C - 0.0862*RH + 5.75', 'source': '2022 Eq. 1', 'url': 'https://doi.org/10.3390/s22249669'}, {'model': 'Barkjohn 2022', 'condition': '570 <= C < 611', 'equation': 'w*Q + (1-w)*L; w = 0.0244*C - 13.9', 'source': '2022 Eq. 2', 'url': 'https://doi.org/10.3390/s22249669'}, {'model': 'Barkjohn 2022', 'condition': 'C >= 611', 'equation': 'Q = 0.000421*C*C + 0.392*C + 3.44', 'source': '2022 Eq. 3', 'url': 'https://doi.org/10.3390/s22249669'}]

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def corrections(cf1, rh):
    assert math.isfinite(cf1) and math.isfinite(rh) and (0 <= rh <= 100)
    linear = 0.524 * cf1 - 0.0862 * rh + 5.75
    if cf1 < 570:
        return (linear, linear, 'linear', 0.0)
    quadratic = 0.000421 * cf1 ** 2 + 0.392 * cf1 + 3.44
    if cf1 >= 611:
        return (linear, quadratic, 'quadratic', 1.0)
    weight = 0.0244 * cf1 - 13.9
    return (linear, weight * quadratic + (1 - weight) * linear, 'transition', weight)

def main():
    OUT.mkdir(exist_ok=True)
    parents, unchanged = ({}, {})
    sources = [source(Path(__file__).resolve()), source(project_path(ROOT, 'make_barkjohn_reports.py')), source(project_path(ROOT, 'analyze_purpleair.py'))]
    for family, folder, pdf_name in [('smoke', 'analysis', 'PurpleAir_atmospheric_wildfire_one_page.pdf'), ('ambient', 'ambient_analysis', 'PurpleAir_ambient_calibrations_F1_F2_one_page.pdf')]:
        path = project_path(project_path(ROOT, folder), 'provenance_and_results.json')
        parent = json.loads(path.read_text(encoding='utf-8'))
        for item in parent['sources'] + parent.get('upstream_sources', []):
            assert sha256(project_path(WORKSPACE, item['file_relative_to_workspace'])) == item['sha256']
        for item in parent['outputs']:
            artifact_path = project_path(ROOT, item['file'])
            assert sha256(artifact_path) == item['sha256']
            unchanged[str(artifact_path)] = item['sha256']
        for artifact_path in [path, project_path(ROOT, pdf_name)]:
            unchanged[str(artifact_path)] = sha256(artifact_path)
            sources.append(source(artifact_path))
        parents[family] = parent
    sources.extend((source(path, url) for path, url in PAPERS))
    all_barkjohn, details, outputs, rows_by_event = ([], [], [], {})
    for event, first, last, _, count in EVENTS:
        prefix = event.replace(' ', '_')
        smoke_path = project_path(ROOT, f'analysis/{prefix}_PM25_atmospheric_corrected_vs_EPA.csv')
        ambient_path = project_path(ROOT, f'ambient_analysis/{prefix}_PM25_ambient_calibrated_vs_EPA.csv')
        smoke, ambient = (read_csv(smoke_path), read_csv(ambient_path))
        assert len(smoke) == len(ambient) == count
        hourly = []
        for s, a in zip(smoke, ambient):
            for key in ['Datetime UTC', 'Datetime NYC', 'PM25 raw standard CF1', 'PM25 raw atmospheric', 'Temperature ambient C', 'Relative humidity ambient percent', 'EPA reference PM25']:
                assert s[key] == a[key]
            assert (s['EPA POC'], s['EPA Method Code']) == ('24', '736')
            cf1, rh, reference = [float(s[key]) for key in ['PM25 raw standard CF1', 'Relative humidity ambient percent', 'EPA reference PM25']]
            linear, extended, branch, weight = corrections(cf1, rh)
            row = {key: s[key] for key in ['Datetime UTC', 'Datetime NYC', 'Sensor Package', 'PM25 raw standard CF1', 'PM25 raw atmospheric', 'Temperature ambient C', 'Relative humidity ambient percent', 'PM25 previous Hojeily hybrid', 'EPA reference PM25', 'Units', 'EPA POC', 'EPA Method Code', 'EPA Qualifier', 'EPA Source File']}
            row.update({'PM25 Barkjohn 2021': linear, 'PM25 Barkjohn 2022': extended, 'Barkjohn 2022 branch': branch, 'Barkjohn 2022 quadratic weight': weight, 'Barkjohn 2022 minus 2021': extended - linear, 'Error Barkjohn 2021 minus EPA': linear - reference, 'Error Barkjohn 2022 minus EPA': extended - reference, 'Barkjohn 2021 negative': linear < 0, 'Barkjohn 2022 negative': extended < 0, 'Humidity basis': 'AQA2020 RH_ambient proxy, not PurpleAir internal RH'})
            for family, previous in [('smoke', s), ('ambient', a)]:
                for method in parents[family]['methods']:
                    if method['id'] not in ['raw_cf1', 'raw_atm', 'hojeily']:
                        row['PM25 Holder ' + family + ' ' + method['label']] = previous[method['column']]
            hourly.append(row)
        target = [float(r['EPA reference PM25']) for r in hourly]
        for method in BARKJOHN_METHODS:
            result = {'event': event, 'local_dates': first + ' to ' + last, 'method_id': method['id'], 'method': method['method'], 'label': method['label'], 'input_field': method['input_field'], 'uses_ambient_proxy': True, 'units': 'ug/m3', **metrics([r[method['column']] for r in hourly], target)}
            all_barkjohn.append(result)
        branch_counts = {branch: sum((r['Barkjohn 2022 branch'] == branch for r in hourly)) for branch in ['linear', 'transition', 'quadratic']}
        details.append({'event': event, 'paired_hours': count, 'local_dates': first + ' to ' + last, 'CF1_range': [min((float(r['PM25 raw standard CF1']) for r in hourly)), max((float(r['PM25 raw standard CF1']) for r in hourly))], 'Barkjohn_2022_branch_counts': branch_counts, 'hours_different_from_2021': sum((r['PM25 Barkjohn 2022'] != r['PM25 Barkjohn 2021'] for r in hourly))})
        path = project_path(OUT, f'{prefix}_PM25_Barkjohn_and_Holder_vs_EPA.csv')
        write_csv(path, hourly)
        outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(hourly), 'sha256': sha256(path)})
        rows_by_event[event] = hourly
        sources.extend([source(smoke_path), source(ambient_path)])
    families = {}
    for family, parent in parents.items():
        methods = parent['methods'][:-1] + BARKJOHN_METHODS + parent['methods'][-1:]
        scores = []
        for event, *_ in EVENTS:
            for method in methods:
                original = all_barkjohn if method['id'].startswith('barkjohn_') else parent['results']
                scores.append(dict(next((r for r in original if r['event'] == event and r['method_id'] == method['id']))))
        families[family] = {'methods': methods, 'results': scores, 'calibration_family': family}
        path = project_path(OUT, f'{family}_with_barkjohn_error_metrics.csv')
        write_csv(path, scores)
        outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(scores), 'sha256': sha256(path)})
    for name, rows in [('barkjohn_error_metrics.csv', all_barkjohn), ('Barkjohn_published_equations.csv', EQUATIONS)]:
        path = project_path(OUT, name)
        write_csv(path, rows)
        outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(rows), 'sha256': sha256(path)})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'families': families, 'barkjohn_methods': BARKJOHN_METHODS, 'barkjohn_results': all_barkjohn, 'equations': EQUATIONS, 'details': details, 'reference': 'EPA Queens College 36-081-0124, corrected T640 POC 24 / method 736', 'input_basis': 'AQA2020 pm25_std (CF1), not ATM or already corrected PM2.5; RH_ambient in percent', 'coefficient_fit': 'None; published coefficients applied unchanged to existing hourly means', 'negative_policy': 'Retain and flag all negative predictions; no zero floor', 'metric_definitions': parents['smoke']['metric_definitions'], 'sources': sources, 'outputs': outputs, 'unchanged_original_artifacts': [{'file_relative_to_workspace': str(Path(path).relative_to(PROJECT_ROOT)), 'sha256': h} for path, h in unchanged.items()], 'limitations': ['Barkjohn equations are transferred from PurpleAir to AQA2020; no actual PurpleAir device validation', 'Ambient RH substitutes for unavailable PurpleAir internal RH; separate PurpleAir A/B channels and corresponding QC are unavailable', 'The 2021 model was developed on 24-hour averages; these are hourly evaluations, matching the existing F1/F2 comparisons', 'The nonlinear 2022 equation is applied to hourly mean CF1/RH; correcting finer-resolution data then averaging can differ', 'Published rounded coefficients and transition weights are used verbatim without re-estimation or clipping', 'Barkjohn rows are identical across the ambient and smoke comparison files because their inputs and equations are unchanged; ambient/smoke labels identify the Holder calibration family']}
    project_path(OUT, 'provenance_and_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    from make_barkjohn_reports import main as make_reports
    make_reports()
    for path, expected in unchanged.items():
        assert sha256(Path(path)) == expected
    print(json.dumps({'details': details, 'results': all_barkjohn}, indent=2))
if __name__ == '__main__':
    main()
