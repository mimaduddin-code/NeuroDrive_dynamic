# -*- coding: utf-8 -*-
"""Langkah 11: identifiabilitas jarak aman efektif d* dengan aproksimasi Laplace pada surrogate.

Model linear lokal pada ruang u in [-1, 1]^14 di lima tingkat permintaan G (u_kelas = -0,85 ... 0,15, sama di empat lengan):
  y_g = J_g [theta + x_g beta] + J_g,s s_g + e,   e ~ N(0, sigma^2)   (sigma = RMSE_log CV surrogate, atau separuhnya)
theta dan beta (kemiringan parameter terhadap indeks kondisi x_g) berprior N(0, 1); ln permintaan berprior sd sl.
Kemiringan d* terhadap x: b_d* = g' beta dengan g = (P8: 0,35; P9: 0,4 sqrt5; P10: 0,5 x 2,25 sqrt5) (turunan d* per satuan u).
Kemiringan benar -0,4 sum(g) = -1,50 m per satuan indeks; rasio deteksi = |b_benar| / sd(b_d*); ambang 2.
Varian: 8 pengamatan (d500, q) atau 12 (+ d50); galat CV atau CV/2; prior permintaan 0,35 atau 0,10; P2-P5 dikunci atau bebas.
Sumber asli: bagian C p2_12_analisis_v3_20261209.py.
"""
import numpy as np
import pandas as pd

from .. import konfigurasi as K
from .sensitivitas import LO14, HI14

U_KELAS = [-0.85, -0.60, -0.35, -0.10, 0.15]
SV = np.sqrt(5.0)
G_DSTAR = {'P8': 0.35, 'P9': 0.4 * SV, 'P10': 0.5 * 2.25 * SV}
KUNCI = ['P2', 'P3', 'P4', 'P5']


class Laplace:
    def __init__(self, fin, keluaran, rmse_log_cv):
        self.fin, self.out = fin, keluaran
        self.F = lambda U: np.column_stack([fin[o].tlog((U + 1) / 2 * (HI14 - LO14) + LO14) for o in keluaran])
        self.Uq = np.array([[u] * 4 for u in U_KELAS]); G = len(U_KELAS)
        Y0 = self.F(np.hstack([np.zeros((G, 10)), self.Uq])); z = Y0[:, :4].mean(1)
        self.x = (z - z.min()) / (z.max() - z.min()) * 2 - 1           # indeks kondisi -1..1 dari rerata ln d500 empat lengan
        self.J = [self._jac(g) for g in range(G)]
        self.sig_cv = np.asarray(rmse_log_cv, float)

    def _jac(self, g, h=1e-3):
        u0 = np.r_[np.zeros(10), self.Uq[g]]; J = np.zeros((len(self.out), 14))
        for i in range(14):
            e = np.zeros(14); e[i] = h; J[:, i] = (self.F((u0 + e)[None])[0] - self.F((u0 - e)[None])[0]) / (2 * h)
        s = (self.Uq[g] + 1) / 2 * (HI14[10:] - LO14[10:]) + LO14[10:]; J[:, 10:] *= 2 * s / (HI14[10:] - LO14[10:])   # per satuan ln s
        return J

    def sd_kemiringan(self, obs, sig, sl, kunci):
        G = len(U_KELAS); bebas = [i for i in range(10) if not (kunci and K.PAR[i] in KUNCI)]; nb, no = len(bebas), len(obs)
        A = np.zeros((no * G, 2 * nb + 4 * G))
        for g in range(G):
            J = self.J[g][obs] / sig[obs][:, None]
            A[no * g:no * g + no, :nb] = J[:, bebas]; A[no * g:no * g + no, nb:2 * nb] = J[:, bebas] * self.x[g]
            A[no * g:no * g + no, 2 * nb + 4 * g:2 * nb + 4 * g + 4] = J[:, 10:]
        C = np.linalg.inv(A.T @ A + np.diag([1.0] * (2 * nb) + [1 / sl ** 2] * (4 * G))); Cb = C[nb:2 * nb, nb:2 * nb]; gv = np.zeros(nb)
        for p_, v in G_DSTAR.items():
            gv[bebas.index(K.PAR.index(p_))] = v
        sd = np.sqrt(np.diag(Cb)); o = {K.PAR[i]: sd[j] for j, i in enumerate(bebas)}; o['sd_b_dstar_m'] = float(np.sqrt(gv @ Cb @ gv))
        return o

    def tabel(self):
        b_true = -0.4 * sum(G_DSTAR.values()); lap = []
        for nm, obs in (('8 (d500, antrean)', [0, 1, 2, 3, 8, 9, 10, 11]), ('12 (+ d50)', list(range(12)))):
            for sn, sig in (('galat CV', self.sig_cv), ('galat CV / 2', self.sig_cv / 2)):
                for sl in (0.35, 0.10):
                    for k in (False, True):
                        r_ = self.sd_kemiringan(obs, sig, sl, k)
                        lap.append(dict(pengamatan=nm, galat=sn, prior_permintaan=sl, kunci_5=k, **r_, rasio_deteksi=abs(b_true) / r_['sd_b_dstar_m']))
        return pd.DataFrame(lap)
