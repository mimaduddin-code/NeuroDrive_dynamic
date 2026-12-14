# -*- coding: utf-8 -*-
"""Langkah 12 (putaran 3): surrogate 14-8-1 x 5 dilatih ulang pada 2.140 run (LHS800, verifikasi 40, langkah 13 putaran 2
100 run, B300 1.200 run), bentuk matriks untuk NumPyro. Resep p3lib.latih_surr (sel notebook 76): pembakuan masukan
(sd + 1e-12), t = ln(1 + y) terbaku, MLP tanh L-BFGS alpha 1e-3, max_iter 5.000, random_state 0..4.
Galat CV 5 lipatan (KFold random_state 0, ensembel per lipatan) menjadi sd kemungkinan: sqrt(RMSE_log^2 + 0,05^2).
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

from .. import konfigurasi as K

OUTS = [f'{j}_{a}' for a in K.ARM for j in ('d500', 'd50', 'q')]
KAMPANYE_2140 = [('II_l06_l07_LHS800_800run', 'hasil_lhs800.jsonl'), ('II_putaran1_verifikasi_40run', 'hasil_verifikasi.jsonl'),
                 ('IV_l13_putaran2_100run', 'hasil_profilB.jsonl'), ('III_B2_B300_1200run', 'hasil_profilB.jsonl')]


def baca_runs(path):
    out = []
    for l in open(path):
        r = json.loads(l); d = r['desain']; e = r['ekstra']; m = r['mop']
        x = [float(d[p]) for p in K.PAR] + [float(d[f'volume_scale_{i}']) for i in range(1, 5)]
        y = {}
        for i, a in enumerate(K.ARM):
            y[f'd500_{a}'] = e[f'dm{9 + i}_s']; y[f'd50_{a}'] = e[f'dm{5 + i}_s']; y[f'q_{a}'] = m[i]['queue_len']
        out.append((r['run_id'], x, y))
    return out


def matriks(folder_vissim, kampanye=KAMPANYE_2140):
    rows = [r for kp, f in kampanye for r in baca_runs(os.path.join(folder_vissim, kp, f))]
    return np.array([r[1] for r in rows]), np.array([[r[2][o] for o in OUTS] for r in rows]), [r[0] for r in rows]


def latih_surr(X, Y, seeds=range(5)):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    warnings.filterwarnings('ignore', category=ConvergenceWarning)    # max_iter 5.000 tercapai pada sebagian anggota, seperti aslinya
    P = {}
    for j, o in enumerate(OUTS):
        mx, sx = X.mean(0), X.std(0) + 1e-12; t = np.log1p(Y[:, j]); mt, st = t.mean(), t.std()
        Z = (X - mx) / sx; tz = (t - mt) / st; W1, b1, W2, b2 = [], [], [], []
        for sd in seeds:
            m = MLPRegressor(hidden_layer_sizes=(8,), activation='tanh', solver='lbfgs', alpha=1e-3, max_iter=5000, random_state=sd).fit(Z, tz)
            W1.append(m.coefs_[0]); b1.append(m.intercepts_[0]); W2.append(m.coefs_[1][:, 0]); b2.append(m.intercepts_[1][0])
        P[o] = dict(mx=mx, sx=sx, mt=mt, st=st, W1=np.array(W1), b1=np.array(b1), W2=np.array(W2), b2=np.array(b2))
    return P


def z_np(P, o, Xin):
    """Ramalan ln(1 + y) dari matriks bobot."""
    f = P[o]; Z = (Xin - f['mx']) / f['sx']
    h = np.tanh(np.einsum('ni,mij->mnj', Z, f['W1']) + f['b1'][:, None, :])
    return f['mt'] + f['st'] * (np.einsum('mnj,mj->mn', h, f['W2']) + f['b2'][:, None]).mean(0)


def validasi_silang(X, Y):
    from sklearn.model_selection import KFold
    pred = np.zeros_like(Y)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        Pf = latih_surr(X[tr], Y[tr])
        for j, o in enumerate(OUTS):
            pred[te, j] = np.expm1(z_np(Pf, o, X[te]))
    rows = []
    for j, o in enumerate(OUTS):
        y, p = Y[:, j], pred[:, j]
        rows.append(dict(keluaran=o, R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), MAPE=100 * np.mean(np.abs(p - y) / y),
                         RMSE_log=np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))))
    return pd.DataFrame(rows)


def sd_kemungkinan(cv):
    """sd tundaan dan antrean per lengan: sqrt(RMSE_log CV^2 + galat rekaman 0,05^2)."""
    c = cv.set_index('keluaran')
    return (np.sqrt(c.loc[[f'd500_{a}' for a in K.ARM], 'RMSE_log'].values ** 2 + K.GALAT_REKAMAN ** 2),
            np.sqrt(c.loc[[f'q_{a}' for a in K.ARM], 'RMSE_log'].values ** 2 + K.GALAT_REKAMAN ** 2))


def simpan_npz(path, P):
    np.savez_compressed(path, **{f'{o}__{k}': v for o, f in P.items() for k, v in f.items()})


def muat_npz(path):
    z = np.load(path); P = {}
    for k in z.files:
        o, kk = k.split('__'); P.setdefault(o, {})[kk] = z[k]
    return P
