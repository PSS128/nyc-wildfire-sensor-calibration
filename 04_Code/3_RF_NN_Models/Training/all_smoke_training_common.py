"""Read source-only records and build shared, embargoed validation partitions."""
import sys
import numpy as np
import pandas as pd
from all_smoke_common import ROOT, SOURCE, FOLDS, MODELS

sys.path.insert(0,str(ROOT/'04_Code/2_Published_Corrections/Holder_and_Barkjohn'))
from analyze_purpleair import metrics
from validate_results import independent_metrics


def score(prediction,reference):
    result=metrics(np.asarray(prediction).tolist(),np.asarray(reference).tolist())
    for key,value in independent_metrics(prediction,reference).items():
        np.testing.assert_allclose(result[key],value,rtol=1e-10,atol=1e-9)
    return result


def setup():
    MODELS.mkdir(parents=True,exist_ok=True)
    source=pd.read_csv(SOURCE)
    assignments=pd.read_csv(FOLDS)   # written by 04_Code/1_Data_Preparation/Barkjohn_and_NYC/build_barkjohn_datasets.py
    assert len(source)==18082 and source.city.nunique()==15
    assert np.isfinite(source[['PA','RH','ref']].to_numpy()).all()
    assert assignments.hr.equals(source.hr) and assignments.city.equals(source.city)
    days=pd.to_datetime(assignments.day_as_recorded)
    indices=np.arange(len(source))
    contexts=[]
    for fold in range(1,6):
        test=assignments.CV_fold.eq(fold)
        train=~test
        for city in source.city.unique():
            withheld=days[test & source.city.eq(city)].drop_duplicates()
            banned=set(withheld) | set(withheld-pd.Timedelta(days=1)) | set(withheld+pd.Timedelta(days=1))
            train &= ~(source.city.eq(city)&days.isin(banned))
            training_days=days[train & source.city.eq(city)].drop_duplicates().to_numpy(dtype='datetime64[D]')
            if len(training_days) and len(withheld):
                distance=np.abs(training_days[:,None]-withheld.to_numpy(dtype='datetime64[D]')[None,:])/np.timedelta64(1,'D')
                assert distance.min()>1
        assert not (train & test).any()
        contexts.append(dict(fold=fold,train=indices[train],test=indices[test],
                             n_train=int(train.sum()),n_test=int(test.sum()),n_embargoed=int((~train&~test).sum())))
    return source,assignments,contexts


def validation_records(source,oof,label):
    assert np.isfinite(oof).all()
    results=[dict(model=label,evaluation='Time-blocked pooled OOF',site='All 15 sites',**score(oof,source.ref))]
    for city in source.city.unique():
        mask=source.city.eq(city)
        results.append(dict(model=label,evaluation='Time-blocked site OOF',site=city,**score(oof[mask],source.loc[mask,'ref'])))
    return results
