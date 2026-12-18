"""Record an immutable descriptor of the completed full-source RF fit."""
import json
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor
from all_smoke_common import ROOT,SOURCE,FOLDS,MODELS,sha256,save_json
from train_all_smoke_rf import PARAMS


def freeze():
    path=MODELS/'RF/RF_All_smoke_Full_data_refit.joblib'
    model=joblib.load(path)
    assert model['source_n']==18082 and model['source_sha256']==sha256(SOURCE)
    assert model['RF'].get_params()==RandomForestRegressor(**PARAMS).get_params()
    descriptor=dict(source=dict(file=SOURCE.relative_to(ROOT).as_posix(),sha256=sha256(SOURCE),n=18082,sites=15),
        settings=PARAMS,training_on_Hojeily=False,target_tuning=False,
        final_model=dict(file=path.relative_to(ROOT).as_posix(),sha256=sha256(path)),
        split_file_sha256=sha256(FOLDS),
        scope='Final full-source model only; source validation results are recorded separately.')
    output=MODELS/'RF/final_model_provenance.json'
    save_json(output,descriptor)
    print(json.dumps(dict(frozen_model_sha256=descriptor['final_model']['sha256'])),flush=True)
    return descriptor


if __name__=='__main__':freeze()
