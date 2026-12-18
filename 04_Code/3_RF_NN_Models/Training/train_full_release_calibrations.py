"""Train the RF and NN on every hour of the Barkjohn release (126,148 hours, 27 location labels).

    python train_full_release_calibrations.py RF [--fold 5]    pilot MLR + 500-tree RF (MAE criterion)
    python train_full_release_calibrations.py NN [--fold 5]    64/32/16 neural network

--fold 0 (default) fits the final model on all hours; --fold 5 holds out date block 5 (with a one-day embargo)
and saves its held-out predictions. Outputs: 03_Results/Trained_Models/Full_Release/{RF,NN}/.
The saved full-release RF was fitted with scikit-learn 1.0.2 (see README).
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from nn_common import ROOT, save_json, sha256

sys.path.insert(0, str(ROOT / '04_Code/2_Published_Corrections/Holder_and_Barkjohn'))
from analyze_purpleair import metrics


OUT = ROOT / '03_Results/Trained_Models/Full_Release'
RELEASE = ROOT / '02_Prepared_Datasets/Barkjohn_Full_Release/Barkjohn_full_release_hourly.csv'
FEATURES = ['CF1', 'RH']
CSV = dict(index=False, float_format='%.17g')
FAMILIES = ['RF', 'NN']


def source():
    """All released hours, in file order, with each row's calendar day."""
    frame = pd.read_csv(RELEASE, float_precision='round_trip')
    assert len(frame) == 126148 and frame.city.nunique() == 27
    return frame, pd.to_datetime(frame.hr).dt.normalize()


def split(frame, days, fold):
    """Training rows, test rows and the number of embargoed rows for one date block (0 = no hold-out)."""
    if not fold:
        return frame, frame.iloc[:0], 0
    test = frame.CV_fold.eq(fold)
    embargo = test.copy()
    day = pd.Timedelta(days=1)
    for _, site in frame.groupby('city'):
        site_days = days.loc[site.index]
        withheld = site_days.loc[test.loc[site.index]].drop_duplicates()
        excluded = set(withheld) | set(withheld - day) | set(withheld + day)
        embargo.loc[site.index] = site_days.isin(excluded)
    assert (embargo | ~test).all()
    return frame.loc[~embargo], frame.loc[test], int((embargo & ~test).sum())


def rf_features(frame, pilot):
    return np.column_stack([pilot.predict(frame[FEATURES].to_numpy()), frame.RH, frame.CF1])


def fit_rf(training, expected_bootstrap, jobs, *, pilot=None, source_path=RELEASE):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.ensemble._forest import _parallel_build_trees
    from sklearn.linear_model import LinearRegression

    y = training['EPA reference'].to_numpy()
    if pilot is None:
        pilot = LinearRegression().fit(training[FEATURES].to_numpy(), y)
    forest = RandomForestRegressor(n_estimators=1, criterion='absolute_error', min_samples_split=10,
                                   random_state=0, max_features=1.0, max_samples=expected_bootstrap,
                                   n_jobs=1)
    x = np.asarray(rf_features(training, pilot), dtype=np.float32)
    forest.fit(x, y)
    forest.set_params(n_estimators=500)
    # The pinned Joblib threading backend needs Windows IPC. Reuse scikit-learn's
    # same tree builder and seed stream with a regular in-process thread pool.
    rng = np.random.RandomState(forest.random_state)
    first = forest._make_estimator(append=False, random_state=rng)
    assert first.random_state == forest.estimators_[0].random_state
    n_bootstrap = expected_bootstrap or len(training)
    pending = [forest._make_estimator(append=False, random_state=rng) for _ in range(499)]
    y_contiguous = np.ascontiguousarray(y[:, None], dtype=np.float64)

    def build_tree(item):
        index, tree = item
        return _parallel_build_trees(tree, forest, x, y_contiguous, None, index, 500,
                                     n_samples_bootstrap=n_bootstrap)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for tree in pool.map(build_tree, enumerate(pending, 1)):
            forest.estimators_.append(tree)
            if len(forest.estimators_) % 25 == 0:
                print(f'RF has fitted {len(forest.estimators_)}/500 trees.', flush=True)
    # Scikit-learn uses one PRNG seeded by each tree's recorded random_state
    # to generate integer bootstrap indices. Verify coverage across the ensemble.
    seen = np.zeros(len(training), dtype=bool)
    for tree in forest.estimators_:
        seen[np.random.RandomState(tree.random_state).randint(0, len(training), size=n_bootstrap)] = True
    assert seen.all() and len(forest.estimators_) == 500
    forest.set_params(n_jobs=1, verbose=0)
    return dict(pilot_MLR=pilot, RF=forest, bootstrap_rows_per_tree=n_bootstrap, source_rows_seen=int(seen.sum()),
                training_rows=len(training), source_sha256=sha256(source_path))


def fit_torch_nn(frame, training, probe, directory, name):
    import torch
    import train_barkjohn_nn as earlier

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    earlier.SOURCE = RELEASE
    earlier.TRAIN_OUT = directory
    source_matrix = frame.rename(columns={'CF1': 'PA', 'EPA reference': 'ref'})
    result, history, diff = earlier.fit(name, source_matrix, training.index.to_numpy(), probe.index.to_numpy())
    pd.DataFrame(history).to_csv(directory / f'{name}_training_history.csv', **CSV)
    path = directory / f'NN_{name}_portable.json'
    bundle = json.loads(path.read_text(encoding='utf-8'))
    bundle.update(features=FEATURES, portable_native_max_abs_difference=diff)
    save_json(path, bundle)
    return path, result


def train(family, fold, bootstrap, jobs):
    frame, days = source()
    training, test, embargo = split(frame, days, fold)
    name = 'full_release' if fold == 0 else f'fold_{fold}'
    directory = OUT / family
    directory.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print(f'Fitting {family} on {len(training):,} Barkjohn hours ({name}).', flush=True)
    probe = test if fold else training.iloc[np.linspace(0, len(training) - 1, 64, dtype=int)]
    if family == 'RF':
        import joblib

        model = fit_rf(training, bootstrap, jobs)
        path = directory / f'RF_{name}.joblib'
        prediction = model['RF'].predict(rf_features(probe, model['pilot_MLR']))
        joblib.dump(model, path, compress=3)
        loaded = joblib.load(path)
        np.testing.assert_allclose(loaded['RF'].predict(rf_features(probe, loaded['pilot_MLR'])), prediction,
                                   rtol=1e-12, atol=1e-10)
        settings = dict(params=model['RF'].get_params(), bootstrap_rows_per_tree=model['bootstrap_rows_per_tree'],
                        source_rows_seen=model['source_rows_seen'], features=['pilot MLR', 'RH', 'CF1'])
    elif family == 'NN':
        path, prediction = fit_torch_nn(frame, training, probe, directory, name)
        settings = json.loads(path.read_text(encoding='utf-8'))['settings']
    meta = dict(family=family, fold=fold, source_file=RELEASE.relative_to(ROOT).as_posix(), source_sha256=sha256(RELEASE),
                training_rows=len(training), validation_rows=len(test), embargoed_rows=embargo, settings=settings,
                model_file=path.relative_to(ROOT).as_posix(), model_sha256=sha256(path),
                training_uses_queens_or_elizabeth=False, elapsed_seconds=round(time.monotonic() - start, 2))
    if fold:
        observed = test[['city', 'id', 'hr', 'EPA reference']].copy()
        observed['prediction'] = prediction
        observed.to_csv(directory / f'{name}_predictions.csv', **CSV)
        meta['validation_metrics'] = metrics(prediction.tolist(), test['EPA reference'].tolist())
    save_json(directory / f'{name}_provenance.json', meta)
    print(f'Saved {family} {name} with {meta["training_rows"]:,} training hours.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=FAMILIES)
    parser.add_argument('--fold', choices=[0, 5], type=int, default=0)
    parser.add_argument('--bootstrap', type=int, default=None, help='RF bootstrap rows per tree')
    parser.add_argument('--jobs', type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    train(args.action, args.fold, args.bootstrap, args.jobs)


if __name__ == '__main__':
    main()
