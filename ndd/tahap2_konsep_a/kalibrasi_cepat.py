# -*- coding: utf-8 -*-
"""Putaran 1 (tahap II): kalibrasi cepat di atas surrogate 800 titik dan verifikasinya di VISSIM (40 run).

Fungsi biaya (README kandidat_800titik_20261210): untuk setiap kelas k dan lengan a
  J = sum_k sum_a [ (ln(1+d^_ka) - ln(1+d_G,ka))^2 / s_d,a^2 + (ln(1+q^_ka) - ln eta_a - ln(1+q_G,ka))^2 / s_q,a^2 ]
      + sum_k sum_a (ln s_ka - ln s~_ka)^2 / 0,35^2
  d^, q^ ramalan surrogate tundaan lengan dan antrean pada (theta_k, s_k); d_G, q_G median Google (target v3);
  eta_a faktor skala antrean per lengan; s_d,a^2 = RMSE_log CV^2 + 0,05^2; s~_ka median skala permintaan titik LHS kelas k.
  M0: satu theta untuk semua kelas; M1: theta per kelas. P1 bulat, D4 (P1 = 1 -> P3 >= 10 m).
CATATAN: skrip evolusi diferensial asli (10 Des 2026) tidak tersimpan di repo maupun notebook; fungsi ini disusun ulang dari
README dan berkas kandidat, lalu diuji dengan menghitung J pada kandidat asli (lihat uji reproduksi tahap II).
Verifikasi VISSIM (deterministik dari hasil_verifikasi.jsonl): galat ramalan surrogate terhadap rerata lima benih dan
koefisien variasi antarbenih (Tabel verifikasi naskah).
"""
import numpy as np
import pandas as pd

from .. import konfigurasi as K
from .sensitivitas import SKALA

GALAT_REKAMAN = 0.05
SD_PRIOR_PERMINTAAN = 0.35


def ringkas_verifikasi(panjang, kandidat):
    """Per model x kelas x keluaran x lengan: rerata dan sd lima benih, ramalan surrogate, target, galat relatif, CV benih."""
    m = panjang.groupby(['model', 'kelas', 'lengan'])[['d500', 'q', 'd50']].agg(['mean', 'std']).reset_index()
    rows = []
    for _, r in m.iterrows():
        kd = kandidat[(kandidat.model == r[('model', '')]) & (kandidat.kelas == r[('kelas', '')])].iloc[0]; a = r[('lengan', '')]
        for o in ('d500', 'q', 'd50'):
            vs, sd = r[(o, 'mean')], r[(o, 'std')]; pr = kd[f'pred_{o}_{a}']
            tg = kd.get(f'target_tundaan_{a}') if o == 'd500' else (kd.get(f'target_antrean_{a}') if o == 'q' else np.nan)
            rows.append(dict(model=r[('model', '')], kelas=r[('kelas', '')], keluaran=o, lengan=a, vissim=vs, sd=sd, surrogate=pr, target=tg,
                             cv_benih=sd / vs, galat_surr=(pr - vs) / vs, galat_google=(vs - tg) / tg if tg == tg else np.nan))
    return pd.DataFrame(rows)


def tabel_verifikasi(rv):
    """Rentang antarkelas dari rerata |galat surrogate| antarlengan (%), dan median CV benih per keluaran (%)."""
    g = rv.assign(ag=rv.galat_surr.abs() * 100).groupby(['model', 'keluaran', 'kelas']).ag.mean().groupby(['model', 'keluaran']).agg(['min', 'max'])
    cv = rv.groupby('keluaran').cv_benih.median() * 100
    return g, cv


class BiayaPutaran1:
    def __init__(self, fin, target, rmse_log_cv, s_median):
        """target: tabel target v3 (lengan, kelas, tundaan_med, antrean_med); rmse_log_cv: dict keluaran -> RMSE_log;
        s_median: dict (lengan, kelas) -> median skala permintaan titik LHS kelas itu."""
        self.fin = fin
        self.dG = {(r.lengan, r.kelas): r.tundaan_med for r in target.itertuples()}
        self.qG = {(r.lengan, r.kelas): r.antrean_med for r in target.itertuples()}
        self.sd = {a: np.hypot(rmse_log_cv[f'd500_{a}'], GALAT_REKAMAN) for a in K.ARM}
        self.sq = {a: np.hypot(rmse_log_cv[f'q_{a}'], GALAT_REKAMAN) for a in K.ARM}
        self.smed = s_median

    def ramal(self, theta, s):
        """theta (n, 10), s (n, 4) -> dict d500_a, q_a, d50_a dalam ln(1 + y)."""
        X = np.hstack([theta, s]); return {o: self.fin[o].tlog(X) for o in self.fin}

    def J(self, theta_k, s_k, eta, rinci=False):
        """theta_k, s_k: dict kelas -> larik (10,) dan (4,); eta: larik (4,). Hasil J (dan bagian data/prior bila rinci)."""
        jd = jp = 0.0
        for k in K.KEL:
            y = self.ramal(np.atleast_2d(theta_k[k]), np.atleast_2d(s_k[k]))
            for i, a in enumerate(K.ARM):
                jd += ((y[f'd500_{a}'][0] - np.log1p(self.dG[(a, k)])) / self.sd[a]) ** 2
                jd += ((y[f'q_{a}'][0] - np.log(eta[i]) - np.log1p(self.qG[(a, k)])) / self.sq[a]) ** 2
                jp += ((np.log(s_k[k][i]) - np.log(self.smed[(a, k)])) / SD_PRIOR_PERMINTAAN) ** 2
        return (jd + jp, jd, jp) if rinci else jd + jp


def terapkan_d4(theta):
    """P1 dibulatkan ke 1..10; bila P1 = 1 maka P3 >= 10 m."""
    th = np.array(theta, float); th[0] = np.clip(np.round(th[0]), 1, 10)
    if th[0] == 1:
        th[2] = max(th[2], K.D4_P3_MIN)
    return th


def evolusi_diferensial(biaya, model='M0', seed=100, maxiter=300, popsize=15):
    """Evolusi diferensial (scipy) atas theta, ln s per kelas x lengan dan ln eta per lengan."""
    from scipy.optimize import differential_evolution
    nk = 1 if model == 'M0' else 4
    bt = [(lo, hi) for lo, hi in zip(K.LO, K.HI)] * nk
    bs = [(np.log(lo), np.log(hi)) for lo, hi in zip(K.SKALA_LO, K.SKALA_HI)] * 4
    be = [(-2.5, 2.5)] * 4

    def urai(v):
        th = [terapkan_d4(v[10 * j:10 * j + 10]) for j in range(nk)]
        th_k = {k: th[0 if nk == 1 else i] for i, k in enumerate(K.KEL)}
        ls = v[10 * nk:10 * nk + 16].reshape(4, 4); s_k = {k: np.exp(ls[i]) for i, k in enumerate(K.KEL)}
        return th_k, s_k, np.exp(v[-4:])
    r = differential_evolution(lambda v: biaya.J(*urai(v)), bt + bs + be, seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-8,
                               polish=True, init='latinhypercube')
    th_k, s_k, eta = urai(r.x)
    return dict(J=r.fun, theta=th_k, s=s_k, eta=eta, nfev=r.nfev)
