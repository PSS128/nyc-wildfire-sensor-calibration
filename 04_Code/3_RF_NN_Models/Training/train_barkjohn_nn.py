"""The fixed 64/32/16 neural network (after Yaqoob et al., 2025), fitted on Barkjohn source data only.

Used as a library by train_all_smoke_nn.py (15 sites) and train_full_release_calibrations.py (full release).
The 3-site network is trained by RF_NN_Barkjohn_Calibration.ipynb. No NYC data are read here, and validation
never selects epochs or parameters.
"""
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler

from nn_common import ROOT, SOURCE, TRAIN_OUT, sha256, save_json, portable_predict

sys.path.insert(0, str(ROOT / '04_Code/2_Published_Corrections/Holder_and_Barkjohn'))
from analyze_purpleair import metrics
from validate_results import independent_metrics

SETTINGS = dict(hidden_layers=[64, 32, 16], inputs=['PA_CF1_ug_m3', 'PurpleAir_internal_RH_percent'],
                output='Reference_PM25_ug_m3', hidden_activation='ReLU', output_activation='linear',
                optimizer='Adam', learning_rate=0.001, betas=[0.9, 0.999], epsilon=1e-7,
                loss='MSE_in_ug_m3_squared', epochs=100, batch_size=32, random_seed=42,
                initialization='Glorot_uniform_weights_zero_bias', weight_decay=0.0,
                input_scaling='StandardScaler_fit_on_each_training_partition_only',
                target_scaling='none', dropout='none', early_stopping=False,
                negative_predictions='retained', dtype='float32', device='CPU', threads=1,
                location_ID='omitted_for_transfer_to_unseen_Queens_site', temperature='not_used')


def new_network():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    network = torch.nn.Sequential(torch.nn.Linear(2, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(),
        torch.nn.Linear(16, 1))
    for layer in network:
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    return network


def score(prediction, reference):
    result = metrics(np.asarray(prediction).tolist(), np.asarray(reference).tolist())
    for key, value in independent_metrics(prediction, reference).items():
        np.testing.assert_allclose(result[key], value, rtol=1e-10, atol=1e-9)
    return result


def fit(name, data, train_idx, test_idx):
    started = time.monotonic()
    x = data[['PA', 'RH']].to_numpy(dtype=float)
    y = data.ref.to_numpy(dtype=float)
    scaler = StandardScaler().fit(x[train_idx])
    xt = torch.tensor(scaler.transform(x[train_idx]), dtype=torch.float32)
    yt = torch.tensor(y[train_idx, None], dtype=torch.float32)
    network = new_network()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-7, weight_decay=0)
    loss_fn = torch.nn.MSELoss()
    history = []
    generator = torch.Generator().manual_seed(42)
    for epoch in range(1, 101):
        network.train()
        order = torch.randperm(len(train_idx), generator=generator)
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(network(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            mse = float(loss_fn(network(xt), yt))
        history.append(dict(fit=name, epoch=epoch, training_MSE_ug_m3_squared=mse))
    layers = [dict(weight=layer.weight.detach().numpy().astype(float).tolist(),
                   bias=layer.bias.detach().numpy().astype(float).tolist())
              for layer in network if isinstance(layer, torch.nn.Linear)]
    bundle = dict(settings=SETTINGS, input_mean=scaler.mean_.tolist(), input_scale=scaler.scale_.tolist(),
                  layers=layers, training_rows=len(train_idx), source_sha256=sha256(SOURCE))
    portable = portable_predict(bundle, x[test_idx])
    with torch.no_grad():
        native = network(torch.tensor(scaler.transform(x[test_idx]), dtype=torch.float32)).numpy().ravel()
    difference = float(np.max(np.abs(native - portable)))
    np.testing.assert_allclose(native, portable, rtol=1e-6, atol=0.0003)
    save_json(TRAIN_OUT / f'NN_{name}_portable.json', bundle)
    torch.save(dict(state_dict=network.state_dict(), settings=SETTINGS,
                    input_mean=scaler.mean_.tolist(), input_scale=scaler.scale_.tolist()),
               TRAIN_OUT / f'NN_{name}.pt')
    print(json.dumps(dict(fit=name, n_train=len(train_idx), n_test=len(test_idx),
                         seconds=round(time.monotonic() - started, 2), **score(portable, y[test_idx]))), flush=True)
    return portable, history, difference
