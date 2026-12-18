"""Parallel tree construction with unchanged RF statistical parameters.

Windows joblib uses named pipes even for its threading pool. Run this source-only
training command with permission for that IPC. Canonical saved models use n_jobs=1.
"""
import json
import os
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
from all_smoke_common import ROOT,SOURCE,FOLDS,MODELS,sha256,save_json
from all_smoke_training_common import setup,score,validation_records
from train_all_smoke_rf import PARAMS,rf_features


def main():
    source,assignments,contexts=setup()
    folder=MODELS/'RF';folder.mkdir(exist_ok=True)
    source_hash=sha256(SOURCE);jobs=min(16,os.cpu_count() or 1)
    all_indices=np.arange(len(source));oof=np.full(len(source),np.nan);records=[];threads_by_fit={}
    tasks=[dict(name='All_smoke_Full_data_refit',train=all_indices,test=all_indices)]
    tasks += [dict(name=f'All_smoke_CV_fold_{ctx["fold"]}',**ctx) for ctx in contexts]
    for task in tasks:
        name=task['name'];path=folder/f'RF_{name}.joblib'
        a,b=source.iloc[task['train']],source.iloc[task['test']]
        started=time.monotonic();model=None
        if path.exists():
            try:
                candidate=joblib.load(path)
                if candidate['source_sha256']==source_hash and candidate['source_n']==len(a) and candidate['RF'].get_params()==RandomForestRegressor(**PARAMS).get_params():model=candidate
            except (OSError,EOFError,ValueError):pass
        if model is None:
            pilot=LinearRegression().fit(a[['PA','RH']],a.ref)
            config=dict(PARAMS,n_jobs=jobs,verbose=1)
            forest=RandomForestRegressor(**config)
            print(json.dumps(dict(status='Training parallel RF',fit=name,n_train=len(a),trees=500,threads=jobs)),flush=True)
            forest.fit(rf_features(a,pilot),a.ref)
            forest.set_params(n_jobs=1,verbose=0)
            assert forest.get_params()==RandomForestRegressor(**PARAMS).get_params()
            model=dict(pilot_MLR=pilot,RF=forest,mode='RF_only_no_upper_cutoff',source_n=len(a),source_sha256=source_hash,
                       note='Pilot MLR is an RF input; every final estimate is RF',training_threads=jobs)
            temporary=path.with_suffix('.joblib.tmp');joblib.dump(model,temporary,compress=3);temporary.replace(path)
        pred=model['RF'].predict(rf_features(b,model['pilot_MLR']))
        threads_by_fit[name]=model.get('training_threads',1)
        saved=joblib.load(path)
        np.testing.assert_allclose(saved['RF'].predict(rf_features(b,saved['pilot_MLR'])),pred,rtol=1e-12,atol=1e-10)
        if 'fold' in task:
            oof[task['test']]=pred
            records.append(dict(model='RF all smoke',evaluation=f'Time-blocked fold {task["fold"]}',site='All 15 sites',**score(pred,b.ref)))
        print(json.dumps(dict(status='Saved parallel RF',fit=name,seconds=round(time.monotonic()-started,2),**score(pred,b.ref))),flush=True)
        if name=='All_smoke_Full_data_refit':
            from freeze_all_smoke_rf_metadata import freeze
            freeze()
        del model,saved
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
        settings=PARAMS,training_on_Hojeily=False,target_tuning=False,input_features=['pilot_MLR','RH','PA'],
        pilot_MLR_inputs=['PA','RH'],cutoff=None,
        folds=[{k:v for k,v in ctx.items() if k not in ['train','test']} for ctx in contexts],
        split_file_sha256=sha256(FOLDS),
        final_model=dict(file=final.relative_to(ROOT).as_posix(),sha256=sha256(final)),
        checks=dict(all_source_rows_predicted_out_of_fold=True,all_final_predictions_RF=True,no_source_rows_removed=True),
        versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version()),
        training_threads_by_fit=threads_by_fit,
        parallelism_note=f'Tree construction used up to {jobs} threads; statistical parameters unchanged. Saved models use n_jobs=1 for portable inference.',
        script=dict(file=Path(__file__).relative_to(ROOT).as_posix(),sha256=sha256(__file__))))
    print(json.dumps(dict(status='RF all smoke complete',pooled=records[5])),flush=True)


if __name__=='__main__':main()
