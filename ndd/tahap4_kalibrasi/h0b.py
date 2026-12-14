# -*- coding: utf-8 -*-
"""Langkah 15 dan triangulasi: uji H0b (satu theta lawan theta per kelas) dan perbandingan konsep A dengan konsep B.

H0b: WAIC (Watanabe 2010) dari 32 titik kemungkinan (16 sel tundaan + 16 sel antrean) dengan 4.000 tarikan posterior per
model (M0 campuran strata menurut P(P1 = j | y), L dan M2 dengan P1 ditarik dari bersyarat penuhnya); dWAIC dan galat
bakunya terhadap model terbaik; kontras kelas - normal untuk P1, P6, P7 (L, M2).
Triangulasi: z = (theta_B - median posterior A) / sqrt(sd_B^2 + sd_A^2), sd_B = sd seragam x sqrt(1 - R2 CV pembaca);
|z| < 2 dianggap konsisten (16 pasangan kelas x parameter, P10 tetap 1,47 di konsep A).
Sumber asli: sel notebook 110 (triangulasi) dan 111 (H0b), 14 Des 2026.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from .. import konfigurasi as K
from .surrogate2140 import z_np

JG = np.arange(2, 11)
BASE = (K.LO + K.HI) / 2.
for _p, _v in K.TETAP.items():
    BASE[K.PAR.index(_p)] = _v


def ll_titik(P, sd_d, sd_q, LTd, LTq, j, P6, P7, lns, le, ga):
    N = len(j); X = np.tile(BASE, (N, 4, 1)); X[:, :, 0] = j; X[:, :, 5] = P6; X[:, :, 6] = P7
    X = np.concatenate([X, np.exp(lns)], -1).reshape(N * 4, 14)
    zd = np.stack([z_np(P, f'd500_{a}', X) for a in K.ARM], -1).reshape(N, 4, 4); zq = np.stack([z_np(P, f'q_{a}', X) for a in K.ARM], -1).reshape(N, 4, 4)
    ld = norm.logpdf(LTd[None], zd, sd_d[None, None]); lq = norm.logpdf(0, zq - le[:, None, :] - ga[:, None, :] * LTq[None], sd_q[None, None])
    return np.concatenate([ld.reshape(N, 16), lq.reshape(N, 16)], 1)


def sampel_posterior(STR, L, M2, N=4000, benih=20261214):
    rng = np.random.default_rng(benih); SMP = {}
    lz = np.array([np.mean(STR[j]['logZ']) for j in JG]); PJ = np.exp(lz - logsumexp(lz))
    js = rng.choice(JG, size=N, p=PJ); rows = {k: [] for k in ['j', 'P6', 'P7', 'lns', 'le', 'ga']}
    for j in JG:
        n = (js == j).sum()
        if n == 0:
            continue
        s = STR[j]['s']; u = s['u'].reshape(-1, 2); i = rng.integers(0, len(u), n)
        rows['j'].append(np.full((n, 4), j)); rows['P6'].append(np.tile(((u[i, 0] + 1) / 2 * 3)[:, None], (1, 4)))
        rows['P7'].append(np.tile(((u[i, 1] + 1) / 2 * 10)[:, None], (1, 4)))
        rows['lns'].append(s['lns'].reshape(-1, 4, 4)[i]); rows['le'].append(s['ln_eta'].reshape(-1, 4)[i]); rows['ga'].append(s['gamma'].reshape(-1, 4)[i])
    SMP['M0'] = {k: np.concatenate(v) for k, v in rows.items()}
    for m, s in [('L', L), ('M2', M2)]:
        tot = s['u2'].reshape(-1, 4, 2).shape[0]; i = rng.choice(tot, N, replace=False)
        u2 = s['u2'].reshape(-1, 4, 2)[i]; w = s['w'].reshape(-1, 4, 9)[i]; cw = np.cumsum(w, -1); r = rng.random((N, 4, 1)); jj = JG[np.minimum((r > cw).sum(-1), 8)]
        SMP[m] = dict(j=jj, P6=(u2[..., 0] + 1) / 2 * 3, P7=(u2[..., 1] + 1) / 2 * 10, lns=s['lns'].reshape(-1, 4, 4)[i], le=s['ln_eta'].reshape(-1, 4)[i],
                      ga=s['gamma'].reshape(-1, 4)[i])
        if m == 'M2':
            SMP[m]['tau'] = s['tau'].reshape(-1, 2)[i]; SMP[m]['sig_h'] = s['sig_h'].reshape(-1)[i]
    return SMP, PJ


def waic_dan_kontras(SMP, P, sd_d, sd_q, LTd, LTq, N=4000):
    WA, LL = {}, {}
    for m, S in SMP.items():
        ll = np.concatenate([ll_titik(P, sd_d, sd_q, LTd, LTq, S['j'][a:a + 500], S['P6'][a:a + 500], S['P7'][a:a + 500], S['lns'][a:a + 500],
                                      S['le'][a:a + 500], S['ga'][a:a + 500]) for a in range(0, N, 500)])
        lppd = logsumexp(ll, 0) - np.log(N); pw = ll.var(0); LL[m] = lppd - pw
        WA[m] = dict(elpd_waic=(lppd - pw).sum(), p_waic=pw.sum(), WAIC=-2 * (lppd - pw).sum(), p_waic_maks_titik=pw.max())
    best = max(WA, key=lambda m: WA[m]['elpd_waic'])
    for m in WA:
        d = LL[best] - LL[m]; WA[m]['dWAIC'] = 2 * d.sum(); WA[m]['se_dWAIC'] = 2 * np.sqrt(len(d) * d.var())
    kt = []
    for m in ['L', 'M2']:
        S = SMP[m]
        for p, arr in [('P1', S['j'].astype(float)), ('P6', S['P6']), ('P7', S['P7'])]:
            for k, kel in enumerate(K.KEL):
                if kel == 'normal':
                    continue
                d = arr[:, k] - arr[:, 1]
                kt.append(dict(model=m, parameter=p, kelas_minus_normal=kel, p05=np.percentile(d, 5), median=np.median(d), p95=np.percentile(d, 95),
                               P_positif=(d > 0).mean(), P_nol=(d == 0).mean(), CrI90_memuat_0=bool(np.percentile(d, 5) <= 0 <= np.percentile(d, 95))))
    return pd.DataFrame(WA).T, pd.DataFrame(kt)


def ringkas_posterior(s):
    """Median, persentil 5/95 dan sd P1 (dari bobot w), P6, P7 per kelas untuk L atau M2."""
    u2 = np.asarray(s['u2']).reshape(-1, 4, 2); wv = np.asarray(s['w']).reshape(-1, 4, 9); out = {}
    for k, kel in enumerate(K.KEL):
        P6 = (u2[:, k, 0] + 1) / 2 * 3; P7 = (u2[:, k, 1] + 1) / 2 * 10; pj = wv[:, k, :].mean(0); cdf = np.cumsum(pj)
        q = lambda p: JG[min(np.searchsorted(cdf, p), 8)]
        out[kel] = {'P1': (q(.5), q(.05), q(.95)), 'P6': tuple(np.percentile(P6, [50, 5, 95])), 'P7': tuple(np.percentile(P7, [50, 5, 95])),
                    'P1_sd': np.sqrt((pj * (JG - (pj * JG).sum()) ** 2).sum()), 'P6_sd': P6.std(), 'P7_sd': P7.std()}
    return out


def triangulasi(thetaB_per_kelas, L, M2):
    B = thetaB_per_kelas.set_index(['kelas', 'parameter'])
    LOp = {'P1': 1, 'P6': 0, 'P7': 0, 'P10': 0.5}; HIp = {'P1': 10, 'P6': 3, 'P7': 10, 'P10': 5.0}
    A = {'L': ringkas_posterior(L), 'M2': ringkas_posterior(M2)}; rows = []
    for kel in K.KEL:
        for p in ['P1', 'P6', 'P7', 'P10']:
            r2 = B.loc[(kel, p), 'R2_cv']; sdB = (HIp[p] - LOp[p]) / np.sqrt(12) * np.sqrt(max(1 - r2, 0)); tb = B.loc[(kel, p), 'theta_B']
            row = dict(kelas=kel, parameter=p, theta_B=tb, sd_pembaca=sdB, R2_cv_pembaca=r2)
            for m in ['L', 'M2']:
                if p == 'P10':
                    med, lo, hi, sda = 1.47, 1.47, 1.47, 0.0
                else:
                    med, lo, hi = A[m][kel][p]; sda = A[m][kel][p + '_sd']
                z = (tb - med) / np.sqrt(sdB ** 2 + sda ** 2)
                row.update({f'{m}_median': med, f'{m}_p05': lo, f'{m}_p95': hi, f'z_{m}': z, f'konsisten_{m}': abs(z) < 2})
            rows.append(row)
    return pd.DataFrame(rows)
