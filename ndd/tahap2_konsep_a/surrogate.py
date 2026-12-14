# -*- coding: utf-8 -*-
"""Langkah 8-9: surrogate maju 14-8-1 (12 keluaran x ensembel 5 MLP) dan mutunya.

Masukan x (14): P1-P10 dan skala permintaan empat lengan (volume_scale_1..4, urutan Barat, Utara, Timur, Selatan).
Keluaran (12): d500, d50, q pada empat lengan. Satu ensembel per keluaran:
  z = (x - mean)/sd;  t = (ln(1 + y) - mu_t)/sd_t;  MLP tanh, L-BFGS, alpha 1e-3, 4.000 iterasi, random_state 0..4;
  ramalan ln(1 + y) = mu_t + sd_t * rerata 5 anggota (naskah: Neural Network Surrogates).
Mutu: validasi silang 5 lipatan (KFold acak, random_state 100 + ulangan), R2, RMSE, MAPE (penyebut max(y, 1)), RMSE_log.
Sumber asli: p2_ens.py dan bagian B-C p2_12_analisis_v3_20261209.py (draf_v3_20261209, 9 Des 2026).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings('ignore', category=ConvergenceWarning)

ARSITEKTUR = {'14-8-1': ((8,), 2), '14-16-1': ((16,), 1), '14-16-8-1': ((16, 8), 1)}   # lapisan tersembunyi, jumlah ulangan CV


class Ens:
    """Ensembel m MLP untuk satu keluaran (ruang ln(1 + y) terbaku)."""

    def __init__(self, h=(8,), m=5, max_iter=4000):
        self.h, self.m, self.max_iter = h, m, max_iter

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mx, self.sx = X.mean(0), X.std(0); self.sx[self.sx == 0] = 1
        t = np.log1p(np.maximum(y, 0)); self.mt, self.st = t.mean(), t.std()
        self.nets = [MLPRegressor(hidden_layer_sizes=self.h, activation='tanh', solver='lbfgs', alpha=1e-3, max_iter=self.max_iter,
                                  random_state=k).fit((X - self.mx) / self.sx, (t - self.mt) / self.st) for k in range(self.m)]
        return self

    def tlog(self, X):
        """Ramalan ln(1 + y)."""
        Z = (np.asarray(X, float) - self.mx) / self.sx
        return self.mt + self.st * np.mean([nn.predict(Z) for nn in self.nets], 0)

    def predict(self, X):
        return np.expm1(self.tlog(X))


def metrik(y, p):
    """R2, RMSE, MAPE (%) dengan penyebut max(y, 1), RMSE pada ln(1 + y)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(R2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), RMSE=float(np.sqrt(((y - p) ** 2).mean())),
                MAPE=float(np.mean(np.abs(p - y) / np.maximum(y, 1.0)) * 100),
                RMSE_log=float(np.sqrt(((np.log1p(p) - np.log1p(np.maximum(y, 0))) ** 2).mean())))


def kolom_keluaran(arm):
    return [f'd500_{a}' for a in arm] + [f'd50_{a}' for a in arm] + [f'q_{a}' for a in arm]


def _cv_satu(X, y, h, rep):
    p = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=100 + rep).split(X):
        p[te] = Ens(h).fit(X[tr], y[tr]).predict(X[te])
    return p


def validasi_silang(df, masukan, keluaran, arsitektur=ARSITEKTUR, n_jobs=-1):
    """CV 5 lipatan untuk setiap arsitektur, keluaran dan ulangan.

    Hasil: (R, oof) -- R tabel metrik per arsitektur x keluaran x ulangan; oof ramalan luar-lipatan 14-8-1 ulangan 0.
    """
    from joblib import Parallel, delayed
    X = df[masukan].values.astype(float)
    tugas = [(nm, h, o, rep) for nm, (h, nrep) in arsitektur.items() for o in keluaran for rep in range(nrep)]
    hasil = Parallel(n_jobs=n_jobs)(delayed(_cv_satu)(X, df[o].values, h, rep) for nm, h, o, rep in tugas)
    res, oof = [], {}
    for (nm, h, o, rep), p in zip(tugas, hasil):
        res.append(dict(arsitektur=nm, keluaran=o, ulangan=rep, **metrik(df[o].values, p)))
        if nm == '14-8-1' and rep == 0:
            oof[o] = p
    R = pd.DataFrame(res); R['jenis'] = R.keluaran.str.split('_').str[0]
    return R, oof


def kinerja_per_keluaran(R, keluaran, arsitektur='14-8-1'):
    """Rerata metrik CV per keluaran (surrogate_kinerja_per_keluaran)."""
    return R[R.arsitektur == arsitektur].groupby('keluaran')[['R2', 'RMSE', 'MAPE', 'RMSE_log']].mean().reindex(keluaran).reset_index()


def banding_arsitektur(R):
    """Rerata R2 dan MAPE per arsitektur x jenis keluaran (surrogate_banding_arsitektur)."""
    return R.groupby(['arsitektur', 'jenis'])[['R2', 'MAPE']].mean().unstack()


def galat_per_pita(df, oof, arm, pita=(0, 60, 150, 300, 1e9), label=('<60 s', '60-150 s', '150-300 s', '>300 s')):
    """MAPE luar-lipatan per pita tundaan lengan (median antarlengan)."""
    gp = []
    for a in arm:
        b = pd.cut(df['d500_' + a], list(pita), labels=list(label))
        for j in ('d500', 'q'):
            y = df[f'{j}_{a}'].values; p = oof[f'{j}_{a}']
            for L in label:
                mk = (b == L).values
                if mk.sum() >= 3:
                    gp.append(dict(jenis=j, pita=L, n=int(mk.sum()), MAPE=float(np.mean(np.abs(p[mk] - y[mk]) / np.maximum(y[mk], 1)) * 100)))
    return pd.DataFrame(gp).groupby(['jenis', 'pita']).agg(n=('n', 'sum'), MAPE_median=('MAPE', 'median')).reset_index()


def kurva_belajar(df, masukan, keluaran, ukuran=(50, 100, 150, None), n_pembagian=3, porsi_uji=0.2, seed=20261209, n_jobs=-1):
    """Kurva belajar: 3 pembagian acak, 20 % uji tetap, latih pada m titik pertama sisa (None = semua sisa)."""
    from joblib import Parallel, delayed
    X = df[masukan].values.astype(float); n = len(df)
    rng = np.random.default_rng(seed); nu = int(round(porsi_uji * n)); split = [rng.permutation(n) for _ in range(n_pembagian)]
    ukuran = [n - nu if m is None else m for m in ukuran]

    def job(sp, m_, o):
        idx = split[sp]; te, pool = idx[:nu], idx[nu:]; y = df[o].values
        return dict(pembagian=sp, n_latih=m_, keluaran=o, **metrik(y[te], Ens((8,)).fit(X[pool[:m_]], y[pool[:m_]]).predict(X[te])))
    lc = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(job)(sp, m_, o) for sp in range(n_pembagian) for m_ in ukuran for o in keluaran))
    lc['jenis'] = lc.keluaran.str.split('_').str[0]
    return lc


def latih_final(df, masukan, keluaran, h=(8,), n_jobs=-1):
    """Surrogate final: satu ensembel per keluaran, dilatih pada semua titik. Hasil dict keluaran -> Ens."""
    from joblib import Parallel, delayed
    X = df[masukan].values.astype(float)
    return dict(zip(keluaran, Parallel(n_jobs=n_jobs)(delayed(lambda o: Ens(h).fit(X, df[o].values))(o) for o in keluaran)))


def jumlah_bobot(h, d_in=14):
    """Jumlah bobot dan bias satu MLP (14-8-1: 129; 14-16-8-1: 385)."""
    lap = [d_in, *h, 1]
    return int(sum(a * b + b for a, b in zip(lap[:-1], lap[1:])))


# ---------------- bentuk matriks (surrogate 840 run putaran 1 dan 2.140 run putaran 3; dipakai NumPyro di tahap IV)
def latih_matriks(D, masukan, keluaran, max_iter=8000, tol=1e-7, m=5):
    """Ensembel 5 MLP 14-8-1 dengan pembakuan masukan bersama, disimpan sebagai matriks bobot.

    FP[o] = dict(mx, sx, mt, st, W1 (m,14,8), b1 (m,8), W2 (m,8), b2 (m,)). Resep sel notebook 40 (surrogate840_ulang):
    max_iter 8.000, tol 1e-7, random_state 0..4, ln(1 + y) terbaku.
    """
    X = D[masukan].values.astype(float); mx, sx = X.mean(0), X.std(0); Z = (X - mx) / sx; FP = {}
    for o in keluaran:
        y = np.log1p(D[o].values); mt, st = y.mean(), y.std(); t = (y - mt) / st
        ms = [MLPRegressor(hidden_layer_sizes=(8,), activation='tanh', solver='lbfgs', alpha=1e-3, max_iter=max_iter, random_state=s, tol=tol).fit(Z, t)
              for s in range(m)]
        FP[o] = dict(mx=mx, sx=sx, mt=mt, st=st, W1=np.stack([n.coefs_[0] for n in ms]), b1=np.stack([n.intercepts_[0] for n in ms]),
                     W2=np.stack([n.coefs_[1][:, 0] for n in ms]), b2=np.array([n.intercepts_[1][0] for n in ms]))
    return FP


class SurrMatriks:
    """F(o, X) -> ramalan y (bukan log) dari matriks bobot FP; F.tlog(o, X) -> ln(1 + y)."""

    def __init__(self, FP):
        self.FP = FP

    def tlog(self, o, X):
        f = self.FP[o]; Z = (np.atleast_2d(np.asarray(X, float)) - f['mx']) / f['sx']
        h = np.tanh(np.einsum('nd,mdh->mnh', Z, f['W1']) + f['b1'][:, None, :])
        return f['mt'] + f['st'] * (np.einsum('mnh,mh->mn', h, f['W2']) + f['b2'][:, None]).mean(0)

    def __call__(self, o, X):
        return np.expm1(self.tlog(o, X))
