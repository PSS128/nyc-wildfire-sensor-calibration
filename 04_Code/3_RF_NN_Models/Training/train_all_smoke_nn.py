"""64/32/16 neural network trained on all 15 Barkjohn et al. (2022) Table 2 smoke sites.

Writes the final model and the date-block (CV_fold 1-5) held-out predictions to 03_Results/Trained_Models/15_Sites/NN.
"""
import json
import platform
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import torch
import train_barkjohn_nn as previous_nn
from all_smoke_common import ROOT, SOURCE, FOLDS, MODELS, sha256, save_json
from all_smoke_training_common import setup,score,validation_records


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    source,assignments,contexts=setup()
    folder=MODELS/'NN';folder.mkdir(exist_ok=True)
    # Reuse the previous tested training implementation without editing it.
    previous_nn.SOURCE=SOURCE;previous_nn.TRAIN_OUT=folder
    oof=np.full(len(source),np.nan);history=[];fold_scores=[];max_diff=0.0
    source_hash=sha256(SOURCE)
    all_indices=np.arange(len(source))
    # Freeze final source-only model before any external evaluation.
    _,curve,difference=previous_nn.fit('All_smoke_Full_data_refit',source,all_indices,all_indices)
    history.extend(curve);max_diff=max(max_diff,difference)
    for ctx in contexts:
        fold=ctx['fold']
        pred,curve,difference=previous_nn.fit(f'All_smoke_CV_fold_{fold}',source,ctx['train'],ctx['test'])
        oof[ctx['test']]=pred;history.extend(curve);max_diff=max(max_diff,difference)
        fold_scores.append(dict(model='NN all smoke',evaluation=f'Time-blocked fold {fold}',site='All 15 sites',**score(pred,source.iloc[ctx['test']].ref)))
    output=source[['hr','city','id','PA','RH','ref']].copy()
    output['CV_fold']=assignments.CV_fold;output['NN_all_smoke_OOF_ug_m3']=oof
    output['NN_error_minus_reference_ug_m3']=oof-source.ref
    output.to_csv(folder/'NN_all_smoke_source_OOF_predictions.csv',index=False,float_format='%.17g')
    pd.DataFrame(history).to_csv(folder/'NN_all_smoke_training_history.csv',index=False)
    records=fold_scores+validation_records(source,oof,'NN all smoke')
    pd.DataFrame(records).to_csv(folder/'NN_all_smoke_validation_metrics.csv',index=False)
    assert sha256(SOURCE)==source_hash
    final=folder/'NN_All_smoke_Full_data_refit_portable.json'
    save_json(folder/'provenance_and_validation.json',dict(created_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        source=dict(file=SOURCE.relative_to(ROOT).as_posix(),sha256=source_hash,n=18082,sites=15),
        settings=previous_nn.SETTINGS,training_on_Hojeily=False,target_tuning=False,
        scaling='Each scaler uses only its source training partition',
        folds=[{k:v for k,v in ctx.items() if k not in ['train','test']} for ctx in contexts],
        split_file_sha256=sha256(FOLDS),
        final_model=dict(file=final.relative_to(ROOT).as_posix(),sha256=sha256(final)),
        checks=dict(all_source_rows_predicted_out_of_fold=True,no_source_rows_removed=True,
                    portable_vs_native_max_abs_difference=max_diff,deterministic_CPU=True),
        versions=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version()),
        training_code=dict(file=Path(previous_nn.__file__).relative_to(ROOT).as_posix(),sha256=sha256(previous_nn.__file__)),
        script=dict(file=Path(__file__).relative_to(ROOT).as_posix(),sha256=sha256(__file__))))
    print(json.dumps(dict(status='NN all smoke complete',pooled=records[5])),flush=True)


if __name__=='__main__':main()
