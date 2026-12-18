"""RF (pilot MLR + RF, no cutoff) trained on all 15 Barkjohn et al. (2022) Table 2 smoke sites.

Writes the final model and the date-block (CV_fold 1-5) held-out predictions to 03_Results/Trained_Models/15_Sites/RF.
Same parameters as the 3-site RF in RF_NN_Barkjohn_Calibration.ipynb.
"""
import gc
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from all_smoke_common import ROOT, SOURCE, FOLDS, MODELS, sha256, save_json
from all_smoke_training_common import setup,score,validation_records

PARAMS=dict(n_estimators=500,min_samples_split=10,criterion='absolute_error',n_jobs=1,
            random_state=0,max_features=1.0,max_depth=None,min_samples_leaf=1,bootstrap=True)


def rf_features(frame,pilot):
    return pd.DataFrame(dict(MLR_estimate_ug_m3=pilot.predict(frame[['PA','RH']]),RH=frame.RH.to_numpy(),PA=frame.PA.to_numpy()))


def train_fit(name,source,train,test,folder):
    started=time.monotonic()
    a,b=source.iloc[train],source.iloc[test]
    pilot=LinearRegression().fit(a[['PA','RH']],a.ref)
    x=rf_features(a,pilot)
    forest=RandomForestRegressor(**PARAMS)
    print(json.dumps(dict(status='Training RF',fit=name,n_train=len(a),trees=500)),flush=True)
    forest.fit(x,a.ref)
    pred=forest.predict(rf_features(b,pilot))
    model=dict(pilot_MLR=pilot,RF=forest,mode='RF_only_no_upper_cutoff',
               source_n=len(a),source_sha256=sha256(SOURCE),
               note='Pilot MLR retained as RF input; all final estimates are RF')
    path=folder/f'RF_{name}.joblib';joblib.dump(model,path,compress=3)
    reread=joblib.load(path)
    np.testing.assert_allclose(reread['RF'].predict(rf_features(b,reread['pilot_MLR'])),pred,rtol=1e-12,atol=1e-10)
    print(json.dumps(dict(status='Saved RF',fit=name,seconds=round(time.monotonic()-started,2),**score(pred,b.ref))),flush=True)
    del model,forest,reread;gc.collect()
    return pred


def main():
    source,assignments,contexts=setup()
    folder=MODELS/'RF';folder.mkdir(exist_ok=True)
    source_hash=sha256(SOURCE)
    all_indices=np.arange(len(source));oof=np.full(len(source),np.nan);records=[]
    train_fit('All_smoke_Full_data_refit',source,all_indices,all_indices,folder)
    for ctx in contexts:
        pred=train_fit(f'All_smoke_CV_fold_{ctx["fold"]}',source,ctx['train'],ctx['test'],folder)
        oof[ctx['test']]=pred
        records.append(dict(model='RF all smoke',evaluation=f'Time-blocked fold {ctx["fold"]}',site='All 15 sites',**score(pred,source.iloc[ctx['test']].ref)))
    output=source[['hr','city','id','PA','RH','ref']].copy()
    output['CV_fold']=assignments.CV_fold;output['RF_all_smoke_OOF_ug_m3']=oof
    output['RF_error_minus_reference_ug_m3']=oof-source.ref
    output.to_csv(folder/'RF_all_smoke_source_OOF_predictions.csv',index=False,float_format='%.17g')
    records+=validation_records(source,oof,'RF all smoke')
    pd.DataFrame(records).to_csv(folder/'RF_all_smoke_validation_metrics.csv',index=False)
    assert sha256(SOURCE)==source_hash
    final=folder/'RF_All_smoke_Full_data_refit.joblib'
    save_json(folder/'provenance_and_validation.json',dict(created_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        source=dict(file=SOURCE.relative_to(ROOT).as_posix(),sha256=source_hash,n=18082,sites=15),
        settings=PARAMS,training_on_Hojeily=False,target_tuning=False,
        input_features=['pilot_MLR','RH','PA'],pilot_MLR_inputs=['PA','RH'],cutoff=None,
        folds=[{k:v for k,v in ctx.items() if k not in ['train','test']} for ctx in contexts],
        split_file_sha256=sha256(FOLDS),
        final_model=dict(file=final.relative_to(ROOT).as_posix(),sha256=sha256(final)),
        checks=dict(all_source_rows_predicted_out_of_fold=True,all_final_predictions_RF=True,no_source_rows_removed=True),
        versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version()),
        parallelism_note='n_jobs=1; parameters match the three-site RF exactly',
        script=dict(file=Path(__file__).relative_to(ROOT).as_posix(),sha256=sha256(__file__))))
    print(json.dumps(dict(status='RF all smoke complete',pooled=records[5])),flush=True)


if __name__=='__main__':main()
