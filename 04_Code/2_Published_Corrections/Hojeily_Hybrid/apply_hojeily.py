"""Apply frozen Hojeily v1.3 NCMs to AQA2020 and score the NYC wildfire windows.

Run with 04_Code/Environments/hojeily_py310/Scripts/python.exe. The archived models require
scikit-learn 1.0.2; see 01_Source_Data/Published_Papers_and_Models/Hojeily_Published_Models/requirements.txt. No model fitting is performed.
"""
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[2]))
from project_paths import PROJECT_ROOT, project_path, relative_key, manifest_hashes, rewrite_document_links
import ast
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
HERE = Path(__file__).resolve().parent
WORKSPACE = PROJECT_ROOT
SOURCES = project_path(HERE, 'sources')
ANALYSIS = project_path(HERE, 'analysis')
REFERENCE = project_path(WORKSPACE, 'Reference_Station_Readings_Queens')
RAW_PATH = project_path(WORKSPACE, 'Hojeily_Data/keystone_package_raw.csv')
PUBLISHED_PATH = project_path(WORKSPACE, 'Hojeily_Data/aqa2020_keystone_data.csv')
MD5S = {'supporting_functions.py': 'd150a6e13e721dd4f9dec109496fcafd', 'pm25_NCM_MLR.txt': 'f811a437503eb2fcf6d149a14fb23ed5', 'pm25_NCM_RF.joblib': '410472271f1c1a9123073943173aeacc', 'NO2_NCM_MLR.txt': '27ce4b7edbe415de2a554036d594839f', 'NO2_NCM_RF.joblib': 'a92e0d33857fb0bb001fec0c88f2acf3', 'O3NO2_NCM_MLR.txt': '3e55f3c7de8c85e220fdc53c8a3ccf10', 'O3_NCM_MLR.txt': 'b95c9a541eaa9bce4b445221ec84b311', 'O3_NCM_RF.joblib': '982560a77661c3f51b42f2bfe4d2f2c2'}
WINDOWS = [('Fire 1', '2023-06-06', '2023-06-09', 'EPA_Reference_Fire_1_2023-06-06_to_2023-06-09_NYC'), ('Fire 2', '2023-06-28', '2023-06-30', 'EPA_Reference_Fire_2_2023-06-28_to_2023-06-30_NYC')]
PARAMETERS = {'pm25': ('PM25', '88101', 'ug/m3'), 'O3': ('O3', '44201', 'ppb'), 'NO2': ('NO2', '42602', 'ppb')}
THRESHOLDS = {'pm25': 40.0, 'NO2': 50.0, 'O3': 75.0}

def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def source_record(path, url=None):
    return {'file_relative_to_workspace': path.relative_to(PROJECT_ROOT).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path), 'url': url}

def load_published_definitions():
    tree = ast.parse(project_path(SOURCES, 'supporting_functions.py').read_text(encoding='utf-8'))
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {'mlr_predictors_dict', 'rf_predictors_dict', 'rf_flags'}:
                    definitions[target.id] = ast.literal_eval(node.value)
    function = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'model_eval'))
    namespace = {'np': np, 'stats': stats, 'mean_squared_error': mean_squared_error}
    exec(compile(ast.Module(body=[function], type_ignores=[]), 'published_model_eval', 'exec'), namespace)
    return (definitions, namespace['model_eval'])

def apply_linear(frame, pollutant):
    with project_path(SOURCES, f'{pollutant}_NCM_MLR.txt').open(newline='', encoding='utf-8') as handle:
        coefficients = next(csv.DictReader(handle))
    prediction = pd.Series(float(coefficients['coef_const']), index=frame.index)
    for key, value in coefficients.items():
        if key.startswith('coef_') and key != 'coef_const':
            prediction = prediction + float(value) * frame[key.removeprefix('coef_')]
    return (prediction, coefficients)

def apply_models(raw, definitions):
    data = raw.copy()
    info = {}
    for pollutant in ['pm25', 'O3NO2', 'NO2', 'O3']:
        if pollutant == 'O3':
            data['O3_est'] = data['O3NO2_MLR'] - data['NO2_Hybrid']
        data[f'{pollutant}_MLR'], coefficients = apply_linear(data, pollutant)
        info[pollutant] = {'linear_coefficients': coefficients}
        if pollutant not in THRESHOLDS:
            continue
        model = joblib.load(project_path(SOURCES, f'{pollutant}_NCM_RF.joblib'))
        model.n_jobs = 1
        features = list(model.feature_names_in_)
        assert features == definitions['rf_predictors_dict'][pollutant]
        assert THRESHOLDS[pollutant] == definitions['rf_flags'][pollutant]
        low = data[f'{pollutant}_MLR'] < THRESHOLDS[pollutant]
        predictor_frame = data.loc[low, features].replace([np.inf, -np.inf], np.nan).dropna()
        rf = pd.Series(np.nan, index=data.index)
        rf.loc[predictor_frame.index] = model.predict(predictor_frame)
        hybrid = data[f'{pollutant}_MLR'].copy()
        hybrid.loc[low] = rf.loc[low]
        data[f'{pollutant}_RF'] = rf
        data[f'{pollutant}_Hybrid'] = hybrid
        data[f'{pollutant}_Branch'] = pd.Series(np.where(low, 'RF', 'MLR'), index=data.index).where(hybrid.notna(), 'missing predictors')
        info[pollutant].update({'rf_features': features, 'rf_tree_count': len(model.estimators_), 'threshold': THRESHOLDS[pollutant], 'threshold_basis': 'MLR-predicted concentration; RF below threshold, MLR at or above'})
    return (data, info)

def metrics(predicted, reference):
    paired = pd.DataFrame({'predicted': predicted, 'reference': reference}).replace([np.inf, -np.inf], np.nan).dropna()
    c, y = (paired['predicted'].to_numpy(), paired['reference'].to_numpy())
    error = c - y
    average = float(y.mean())
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mbe = float(error.mean())
    r_squared = float(np.corrcoef(c, y)[0, 1] ** 2)
    determination = float(1 - np.sum(error ** 2) / np.sum((y - average) ** 2))
    assert np.isclose(mae, mean_absolute_error(y, c), atol=1e-12)
    assert np.isclose(rmse, mean_squared_error(y, c, squared=False), atol=1e-12)
    assert np.isclose(determination, r2_score(y, c), atol=1e-12)
    return {'n': len(paired), 'reference_mean': average, 'calibrated_mean': float(c.mean()), 'MAE': mae, 'RMSE': rmse, 'MBE': mbe, 'NMAE': mae / average, 'NRMSE': rmse / average, 'NMBE': mbe / average, 'percent_bias': mbe / average * 100, 'Pearson_r_squared': r_squared, 'coefficient_of_determination_R_squared': determination}

def verify_metrics_implementation():
    known = metrics(pd.Series([2.0, 3.0, 4.0]), pd.Series([1.0, 2.0, 3.0]))
    expected = {'MAE': 1.0, 'RMSE': 1.0, 'MBE': 1.0, 'NMAE': 0.5, 'NRMSE': 0.5, 'NMBE': 0.5, 'percent_bias': 50.0, 'Pearson_r_squared': 1.0, 'coefficient_of_determination_R_squared': -0.5}
    assert all((np.isclose(known[key], value, atol=1e-12) for key, value in expected.items()))

def main():
    assert sklearn.__version__ == '1.0.2', 'Use the isolated Python 3.10 environment'
    ANALYSIS.mkdir(exist_ok=True)
    verify_metrics_implementation()
    sources = []
    for name, expected in MD5S.items():
        path = project_path(SOURCES, name)
        assert digest(path, 'md5') == expected, f'Zenodo checksum mismatch: {name}'
        sources.append({**source_record(path, f'https://zenodo.org/records/16989885/files/{name}?download=1'), 'zenodo_md5_verified': expected})
    assert digest(RAW_PATH, 'md5') == 'f74431fba1ea7093a01cdf4c2d64f469'
    assert digest(PUBLISHED_PATH, 'md5') == '0e25599dc66bcab049eb0a391589912f'
    for path in [RAW_PATH, PUBLISHED_PATH]:
        sources.append(source_record(path, f'https://zenodo.org/records/16989885/files/{path.name}?download=1'))
    raw = pd.read_csv(RAW_PATH)
    raw.index = pd.to_datetime(raw.pop('Datetime'), utc=True)
    raw = raw.drop(columns=['Datetime.1'])
    assert raw.index.is_unique
    assert np.allclose(raw['O3_sensor'], raw['O3NO2_sensor'] - raw['NO2_sensor'], equal_nan=True, atol=1e-12)
    definitions, published_metrics = load_published_definitions()
    calibrated, model_info = apply_models(raw, definitions)
    published = pd.read_csv(PUBLISHED_PATH)
    published.index = pd.to_datetime(published.pop('Datetime(UTC)'), utc=True)
    assert published.index.is_unique
    controls = []
    for column in ['pm25_MLR', 'pm25_Hybrid', 'NO2_MLR', 'NO2_Hybrid', 'O3NO2_MLR', 'O3_MLR', 'O3_Hybrid']:
        pair = pd.concat([calibrated[column].rename('recomputed'), published[column].rename('archived')], axis=1).dropna()
        difference = np.abs(pair['recomputed'] - pair['archived'])
        controls.append({'column': column, 'compared_hours': len(pair), 'max_absolute_difference': float(difference.max()), 'mean_absolute_difference': float(difference.mean()), 'median_absolute_difference': float(difference.median()), 'hours_matching_at_1e_minus_8': int((difference < 1e-08).sum()), 'fraction_matching_at_1e_minus_8': float((difference < 1e-08).mean()), 'all_hours_match_at_1e_minus_8': bool(np.allclose(pair['recomputed'], pair['archived'], atol=1e-08, rtol=1e-10))})
    print('Model reproduction checks:', json.dumps(controls, indent=2), flush=True)
    assert all((record['median_absolute_difference'] < 1e-08 for record in controls))
    pd.DataFrame(controls).to_csv(project_path(ANALYSIS, 'archived_calibration_reproduction_checks.csv'), index=False)
    results, baselines, sensitivity, outputs = ([], [], [], [])
    for event, first_date, last_date, folder_name in WINDOWS:
        folder = project_path(REFERENCE, folder_name)
        event_manifest_path = project_path(folder, 'metadata/provenance_and_validation.json')
        event_manifest = json.loads(event_manifest_path.read_text(encoding='utf-8'))
        sources.append(source_record(event_manifest_path))
        expected_hashes = manifest_hashes(event_manifest, folder)
        grid = pd.date_range(pd.Timestamp(first_date, tz='America/New_York'), pd.Timestamp(last_date, tz='America/New_York') + pd.Timedelta(days=1), freq='h', inclusive='left').tz_convert('UTC')
        for pollutant, (label, code, unit) in PARAMETERS.items():
            filename = f'{label}_{code}_Queens.csv'
            reference_path = project_path(folder, filename)
            assert digest(reference_path) == expected_hashes[filename]
            reference = pd.read_csv(reference_path, dtype=str, keep_default_na=False)
            reference.index = pd.to_datetime(reference['Date GMT'] + ' ' + reference['Time GMT'], utc=True)
            assert reference.index.is_unique
            assert ((reference['State Code'] == '36') & (reference['County Code'] == '081') & (reference['Site Num'] == '0124') & (reference['Parameter Code'] == code)).all()
            values = pd.to_numeric(reference['Sample Measurement'])
            if pollutant == 'O3':
                assert set(reference['Units of Measure']) == {'Parts per million'}
                values = values * 1000.0
            elif pollutant == 'NO2':
                assert set(reference['Units of Measure']) == {'Parts per billion'}
            else:
                assert set(reference['Units of Measure']) == {'Micrograms/cubic meter (LC)'}
                assert set(zip(reference['POC'], reference['Method Code'])) == {('24', '736')}
            data = pd.DataFrame(index=grid)
            data['Datetime NYC'] = grid.tz_convert('America/New_York').astype(str)
            data['Sensor Package'] = 'AQA2020'
            data['raw_sensor_signal'] = raw[f'{pollutant}_sensor'].reindex(grid)
            data['raw_sensor_units'] = 'ug/m3' if pollutant == 'pm25' else 'V'
            for stage in ['MLR', 'RF', 'Hybrid', 'Branch']:
                data[f'{pollutant}_{stage}'] = calibrated[f'{pollutant}_{stage}'].reindex(grid)
            data['reference_concentration'] = values.reindex(grid)
            data['comparison_units'] = unit
            for field in ['POC', 'Method Code', 'Qualifier', 'Source File']:
                data[f'EPA {field}'] = reference[field].reindex(grid)
            data['error_calibrated_minus_reference'] = data[f'{pollutant}_Hybrid'] - data['reference_concentration']
            data['paired_valid'] = data[[f'{pollutant}_Hybrid', 'reference_concentration']].notna().all(axis=1)
            result = metrics(data[f'{pollutant}_Hybrid'], data['reference_concentration'])
            result = {'event': event, 'local_dates': first_date + ' to ' + last_date, 'pollutant': label, 'units': unit, 'expected_hours': len(grid), 'reference_hours': len(reference), 'calibrated_hours': int(data[f'{pollutant}_Hybrid'].notna().sum()), 'RF_hours': int((data[f'{pollutant}_Branch'] == 'RF').sum()), 'MLR_hours': int((data[f'{pollutant}_Branch'] == 'MLR').sum()), **result}
            paired = data.loc[data['paired_valid']]
            authored = published_metrics(paired[f'{pollutant}_Hybrid'], paired['reference_concentration'], LOD=False)
            for ours, theirs in [('MAE', 'mae'), ('RMSE', 'rmse'), ('MBE', 'mbe'), ('NMAE', 'nmae'), ('NRMSE', 'nrmse'), ('percent_bias', 'pbias'), ('Pearson_r_squared', 'r2')]:
                assert np.isclose(result[ours], authored[theirs], rtol=1e-10, atol=1e-10)
            results.append(result)
            if pollutant == 'pm25':
                baseline = metrics(data['raw_sensor_signal'], data['reference_concentration'])
                baselines.append({'event': event, 'pollutant': label, 'units': unit, **baseline})
                alternate_path = project_path(folder, 'all_POCs/PM25_88101_Queens.csv')
                assert digest(alternate_path) == expected_hashes['all_POCs/PM25_88101_Queens.csv']
                alternate = pd.read_csv(alternate_path, dtype=str)
                alternate = alternate.loc[(alternate['POC'] == '4') & (alternate['Method Code'] == '236')]
                alternate.index = pd.to_datetime(alternate['Date GMT'] + ' ' + alternate['Time GMT'], utc=True)
                assert alternate.index.is_unique
                sensitivity.append({'event': event, 'reference_version': 'original POC 4 / method 236', **metrics(data[f'{pollutant}_Hybrid'], pd.to_numeric(alternate['Sample Measurement']))})
                sources.append(source_record(alternate_path))
            path = project_path(ANALYSIS, f"{event.replace(' ', '_')}_{label}_calibrated_vs_EPA.csv")
            data.index.name = 'Datetime UTC'
            data.to_csv(path)
            outputs.append({'file': path.relative_to(PROJECT_ROOT).as_posix(), 'rows': len(data), 'sha256': digest(path)})
            sources.append(source_record(reference_path))
    pd.DataFrame(results).to_csv(project_path(ANALYSIS, 'wildfire_error_metrics.csv'), index=False)
    pd.DataFrame(baselines).to_csv(project_path(ANALYSIS, 'PM25_uncalibrated_baseline.csv'), index=False)
    pd.DataFrame(sensitivity).to_csv(project_path(ANALYSIS, 'PM25_original_reference_sensitivity.csv'), index=False)
    for name in ['wildfire_error_metrics.csv', 'PM25_uncalibrated_baseline.csv', 'PM25_original_reference_sensitivity.csv', 'archived_calibration_reproduction_checks.csv']:
        outputs.append({'file': relative_key(project_path(ANALYSIS, name)), 'sha256': digest(project_path(ANALYSIS, name))})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'sensor_package': 'AQA2020', 'method': 'Frozen archived v1.3 MLR/RF hybrid network calibration models; identity transfer for the keystone; no training or fitting on wildfire hours', 'models': model_info, 'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'joblib': joblib.__version__}, 'reproduction_against_published_nonwildfire_calibrated_data': controls, 'metrics_match_authors_model_eval_function': True, 'analytical_bias_control_test_passed': True, 'metric_definitions': {'e': 'calibrated sensor minus EPA reference, paired finite hours only', 'MAE': 'mean(abs(e))', 'RMSE': 'sqrt(mean(e^2))', 'MBE': 'mean(e)', 'NMAE': 'MAE / paired reference mean', 'NRMSE': 'RMSE / paired reference mean', 'NMBE': 'MBE / paired reference mean', 'percent_bias': '100*NMBE', 'Pearson_r_squared': 'corr(calibrated, reference)^2', 'coefficient_of_determination_R_squared': '1 - sum(e^2)/sum((reference - mean(reference))^2)'}, 'results': results, 'PM25_uncalibrated_baselines': baselines, 'PM25_reference_version_sensitivity': sensitivity, 'sources': sources, 'outputs': outputs, 'paper': 'https://doi.org/10.1021/acsestair.5c00205', 'correction': 'https://doi.org/10.1021/acsestair.6c00297', 'repository': 'https://zenodo.org/records/16989885', 'limitations': ['AQA2020 keystone evaluation; field-package raw data and transfer coefficients were not applied to another package', 'EPA-preferred current corrected PM2.5 reference; exact study historical extraction is unavailable', 'Archived full-precision gas MLR coefficients differ from the rounded supplemental equations; the archived coefficient/model files were used', "Published raw release is not fully QC'd and differs from the processed archive at some hours (including ambient RH); most control predictions match to 1e-8 but exact full-series reproduction is not claimed", "Both requested windows fall in the paper's excluded wildfire period; this is application of frozen models to smoke conditions", 'Missing EPA hours excluded pairwise; no interpolation, refitting, clipping, or removal of informational fire flags']}
    project_path(ANALYSIS, 'provenance_and_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Wildfire results:', json.dumps(results, indent=2), flush=True)
if __name__ == '__main__':
    main()
