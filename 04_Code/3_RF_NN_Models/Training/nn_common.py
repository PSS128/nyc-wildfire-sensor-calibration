"""Portable inference and project paths for the Barkjohn-trained neural network."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / '02_Prepared_Datasets/Barkjohn_3_Sites/Barkjohn_3_sites_hourly.csv'
FOLDS = ROOT / '02_Prepared_Datasets/Barkjohn_3_Sites/Barkjohn_3_sites_fold_assignments.csv'
TRAIN_OUT = ROOT / '03_Results/Trained_Models/3_Sites'   # default folder; the 15-site and full-release scripts set their own
PAPER = 'https://doi.org/10.1109/ICMI65310.2025.11141277'
AUTHOR_COPY = 'https://www.researchgate.net/publication/395376203_Machine_Learning_Calibration_to_Air_Sensor_Data_During_Wildfire_Smoke_Events'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def portable_predict(bundle, features):
    """Standardize using source-only constants, then evaluate four dense layers."""
    values = (np.asarray(features, dtype=np.float64) - bundle['input_mean']) / bundle['input_scale']
    for i, layer in enumerate(bundle['layers']):
        values = values @ np.asarray(layer['weight']).T + np.asarray(layer['bias'])
        if i < 3:
            values = np.maximum(values, 0)
    return values.reshape(-1)
