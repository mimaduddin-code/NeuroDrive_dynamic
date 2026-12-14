# -*- coding: utf-8 -*-
"""Langkah B3-B5: ANN pembaca konsep B (profil tundaan -> theta) dan theta_B pada profil Google.

Masukan (per set): ln(1 + d50) dan ln(1 + d500) VISSIM di 4 kelas x 4 lengan (32 nilai; pembaca bersama), atau per kelas
16 nilai + one-hot kelas (pembaca per kelas, 4 baris per set). Keluaran: theta P1-P10 terbaku ke [0, 1].
MLP 16 neuron tanh, L-BFGS, 3.000 iterasi; alpha dipilih dari kisi 0,001-300 dengan CV 3 lipatan di dalam data latih
(GroupKFold per set untuk pembaca per kelas); ensembel 3 anggota. Mutu: R2 CV 5 lipatan (KFold random_state 0 /
GroupKFold) pada 100, 150, ..., 300 set (gerbang B4).
Profil Google: d50 Google dikali kappa per lengan (d50 VISSIM lebih besar karena seksi 50 m VISSIM termasuk antrean
yang dihitung ulang), d500 Google apa adanya; kappa = exp(median antarposterior rerata kelas normal-jenuh dari
ln(1 + d50 surrogate) - ln(1 + d50 Google)) pada posterior M2 putaran 2.
Sumber asli: sel notebook cloud 62-65 (p2_B5_akhir_20261213.py, 13 Des 2026).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor

from .. import konfigurasi as K

ALPHA = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0, 300.0]


def data_b300(rekaman):
    """Rekaman jsonl B300 -> dict DF, X (set x 32), Y (set x 10, terbaku), O50, O500, SC (set x kelas x lengan), sets."""
    rows = []
    for r in rekaman:
        d, e = r['desain'], r['ekstra']
        rows.append(dict(set_id=d['set_id'], kelas=d['kelas'], **{p: d[p] for p in K.PAR}, **{f's{i}': d[f'volume_scale_{i}'] for i in range(1, 5)},
                         **{f'd50_{a}': e[f'dm{5 + i}_s'] for i, a in enumerate(K.ARM)}, **{f'd500_{a}': e[f'dm{9 + i}_s'] for i, a in enumerate(K.ARM)},
                         **{f'q_{a}': r['mop'][i]['queue_len'] for i, a in enumerate(K.ARM)}))
    DF = pd.DataFrame(rows); sets = sorted(DF.set_id.unique()); NS = len(sets)
    O50, O500, SC, Y = np.zeros((NS, 4, 4)), np.zeros((NS, 4, 4)), np.zeros((NS, 4, 4)), np.zeros((NS, 10))
    for i, s in enumerate(sets):
        g = DF[DF.set_id == s].set_index('kelas')
        for k, kel in enumerate(K.KEL):
            O50[i, k] = [g.loc[kel, f'd50_{a}'] for a in K.ARM]; O500[i, k] = [g.loc[kel, f'd500_{a}'] for a in K.ARM]
            SC[i, k] = [g.loc[kel, f's{j}'] for j in range(1, 5)]
        Y[i] = (g.loc['normal', K.PAR].values.astype(float) - K.LO) / (K.HI - K.LO)
    X = np.c_[np.log1p(O50).reshape(NS, -1), np.log1p(O500).reshape(NS, -1)]
    return dict(DF=DF, X=X, Y=Y, O50=O50, O500=O500, SC=SC, sets=sets)


def _mlp(a, seed):
    return MLPRegressor(hidden_layer_sizes=(16,), activation='tanh', solver='lbfgs', alpha=a, max_iter=3000, random_state=seed)


def latih(Xtr, Ytr, seed, alpha=None, grup=None):
    """Pembaca: pilih alpha (CV 3 lipatan) lalu ensembel 3 MLP. Hasil (fungsi ramal, alpha)."""
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-9; Z = (Xtr - mx) / sx
    if alpha is None:
        sk = GroupKFold(3) if grup is not None else KFold(3, shuffle=True, random_state=seed); mse = []
        for a in ALPHA:
            e = [((_mlp(a, seed).fit(Z[tr], Ytr[tr]).predict(Z[te]) - Ytr[te]) ** 2).mean() for tr, te in sk.split(Z, Ytr, grup)]
            mse.append(np.mean(e))
        alpha = ALPHA[int(np.argmin(mse))]
    ens = [_mlp(alpha, seed * 10 + m).fit(Z, Ytr) for m in range(3)]
    return (lambda Xn: np.mean([m.predict((Xn - mx) / sx) for m in ens], 0)), alpha


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def data_kelas(B, idx):
    xs, ys, gr = [], [], []
    for i in idx:
        for k in range(4):
            xs.append(np.r_[np.log1p(B['O50'][i, k]), np.log1p(B['O500'][i, k]), np.eye(4)[k]]); ys.append(B['Y'][i]); gr.append(i)
    return np.array(xs), np.array(ys), np.array(gr)


def cv_bersama(B, nset, seed=0):
    Xs, Ys = B['X'][:nset], B['Y'][:nset]; Yh = np.zeros_like(Ys); al = []
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(Xs)):
        g, a = latih(Xs[tr], Ys[tr], 100 + f); Yh[te] = g(Xs[te]); al.append(a)
    return r2(Ys, Yh), al


def cv_kelas(B, nset):
    Xk, Yk, gr = data_kelas(B, range(nset)); Yh = np.zeros_like(Yk); al = []
    for f, (tr, te) in enumerate(GroupKFold(5).split(Xk, Yk, gr)):
        g, a = latih(Xk[tr], Yk[tr], 200 + f, grup=gr[tr]); Yh[te] = g(Xk[te]); al.append(a)
    return r2(Yk, Yh), al


def kurva_belajar(B, ukuran=(100, 150, 200, 250, 300)):
    """Gerbang B4: R2 CV pembaca bersama dan per kelas per jumlah set, dan alpha terpilih."""
    out = []
    for n in ukuran:
        rb, ab = cv_bersama(B, n); rk, ak = cv_kelas(B, n)
        out.append(dict(n_set=n, **{f'R2b_{p}': v for p, v in zip(K.PAR, rb)}, R2b_rerata=rb.mean(), alpha_b=str(ab),
                        **{f'R2k_{p}': v for p, v in zip(K.PAR, rk)}, R2k_rerata=rk.mean(), alpha_k=str(ak)))
    return pd.DataFrame(out)


def kappa_d50(z50_posterior, g50):
    """z50_posterior (S, kelas, lengan) ramalan ln(1 + d50) surrogate di sampel posterior; g50 (kelas, lengan) d50 Google."""
    lk = (z50_posterior[:, 1:] - np.log1p(g50)[None, 1:]).mean(1)
    lk4 = (z50_posterior - np.log1p(g50)[None]).mean(1)
    return pd.DataFrame(dict(lengan=K.ARM, kappa_median=np.exp(np.median(lk, 0)), kappa_p5=np.exp(np.percentile(lk, 5, 0)),
                             kappa_p95=np.exp(np.percentile(lk, 95, 0)), kappa_4kelas_median=np.exp(np.median(lk4, 0))))


def theta_b(B, g50, g500, kappa, r2_akhir):
    """theta_B pembaca bersama dan per kelas pada profil Google terkoreksi; sd antarlipatan; cakupan masukan.

    g50, g500: (kelas, lengan) median Google; kappa: (lengan,); r2_akhir: baris kurva belajar 300 set.
    """
    lnk = np.log(kappa); X, Y = B['X'], B['Y']; NS = len(Y)
    z50g = np.log1p(g50) + lnk[None]; XG = np.r_[z50g.ravel(), np.log1p(g500).ravel()][None]
    nama = [f'd50_{k}_{a}' for k in K.KEL for a in K.ARM] + [f'd500_{k}_{a}' for k in K.KEL for a in K.ARM]
    CAK = pd.DataFrame(dict(masukan=nama, google_terkoreksi=XG[0], persentil_dalam_latih=[(X[:, i] < XG[0, i]).mean() * 100 for i in range(32)]))
    fA, aA = latih(X, Y, 0); yA = fA(XG)[0]
    yF = np.array([latih(X[tr], Y[tr], 100 + f)[0](XG)[0] for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X))])
    TA = pd.DataFrame(dict(parameter=K.PAR, theta_B=K.LO + np.clip(yA, 0, 1) * (K.HI - K.LO), sd_lipatan=yF.std(0) * (K.HI - K.LO),
                           luar_0_1=(yA < 0) | (yA > 1), R2_cv=[r2_akhir[f'R2b_{p}'] for p in K.PAR]))
    Xk, Yk, gr = data_kelas(B, range(NS)); fK, aK = latih(Xk, Yk, 1, grup=gr)
    XGk = np.array([np.r_[z50g[k], np.log1p(g500[k]), np.eye(4)[k]] for k in range(4)]); yK = fK(XGk)
    yKf = np.array([latih(Xk[tr], Yk[tr], 200 + f, grup=gr[tr])[0](XGk) for f, (tr, te) in enumerate(GroupKFold(5).split(Xk, Yk, gr))])
    TK = pd.DataFrame([dict(kelas=K.KEL[k], parameter=p, theta_B=K.LO[j] + np.clip(yK[k, j], 0, 1) * (K.HI - K.LO)[j],
                            sd_lipatan=yKf[:, k, j].std() * (K.HI - K.LO)[j], luar_0_1=bool((yK[k, j] < 0) | (yK[k, j] > 1)), R2_cv=r2_akhir[f'R2k_{p}'])
                       for k in range(4) for j, p in enumerate(K.PAR)])
    return dict(bersama=TA, per_kelas=TK, cakupan=CAK, alpha_bersama=aA, alpha_kelas=aK)
