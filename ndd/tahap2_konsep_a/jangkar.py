# -*- coding: utf-8 -*-
"""Jangkar permintaan tiga target dan arah hubungan kondisi-perilaku (putaran 1, naskah: Demand Anchor ...).

Target: median set sintetis galat 5 % (sintesis_galat5pct_seed20261209_v2.csv) pukul 06.00-20.59 per lengan x kelas.
Jangkar: 16 permintaan (naik monoton antar kelas per lengan) dan 4 ln eta dicari pada theta tengah rentang, Powell 6 titik
awal, dengan bobot tundaan : antrean : volume = 1 : 0,25 : 0,0625 (sd 0,10 / 0,20 / 0,40); kelas jenuh memakai volume
sebagai batas bawah (volume = kapasitas). Lalu:
  ketersediaan  : pita 95 % tundaan akibat theta (20.000 sampel, D4) di permintaan terjangkar dan jumlah run LHS +-15 %;
  perilaku<-kondisi : theta berbobot kemungkinan tundaan per kelas, kemiringan terhadap ln delta dan z;
  kondisi<-perilaku : Sobol total ln delta rerata lengan terhadap P1-P10 di tiap jangkar (Jansen, 4.096 sampel).
Surrogate: 840 run (LHS800 + verifikasi 40), bentuk matriks (surrogate.SurrMatriks).
Sumber asli: p2_jangkar_siang0621.py (salinan sel 217, 220, 222, akun Team, 11 Des 2026); modul kalibrasi_akhir_inti dan
surrogate_penuh_840run.pkl akun Team tidak tersimpan, sehingga surrogate 840 dilatih ulang dengan resep sel 40.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .. import konfigurasi as K

SD_D, SD_Q, SD_V = 0.10, 0.20, 0.40
VARIAN = {'berbobot (tundaan>antrean>volume)': (1, 1, 1), 'tundaan saja': (1, 0, 0), 'antrean saja': (0, 1, 0), 'volume saja': (0, 0, 1)}


def target_sintetis_siang(S_):
    j = pd.to_datetime(S_.waktu).dt.hour; S_ = S_[(j >= 6) & (j < 21)]
    return S_.groupby(['lengan', 'kelas_sintesis']).agg(n=('tundaan_sintesis_s', 'size'), tundaan_med=('tundaan_sintesis_s', 'median'),
                                                        antrean_med=('antrean_sintesis_m', 'median'), vinv_med=('vol_inversi_sintesis_kend', 'median'))


class Jangkar:
    def __init__(self, F, T):
        self.F, self.ARM, self.KEL = F, K.ARM, K.KEL
        self.Td = np.array([[T.loc[(a, k), 'tundaan_med'] for a in K.ARM] for k in K.KEL])
        self.Tq = np.array([[T.loc[(a, k), 'antrean_med'] for a in K.ARM] for k in K.KEL])
        self.Tv = np.array([[T.loc[(a, k), 'vinv_med'] for a in K.ARM] for k in K.KEL])
        self.BASE = K.VOL_PER_SKALA; self.VLO, self.VHI = K.SKALA_LO, K.SKALA_HI; self.th_ref = (K.LO + K.HI) / 2

    @staticmethod
    def urai(z):
        l0 = z[:4]; inc = np.exp(z[4:16].reshape(4, 3)); lns = np.column_stack([l0, l0[:, None] + np.cumsum(inc, 1)]).T   # kelas x lengan
        return lns, z[16:20]

    def J(self, z, w=(1, 1, 1)):
        lns, le = self.urai(z); tot = 0.; F = self.F
        for k in range(4):
            s = np.exp(lns[k]); X = np.r_[self.th_ref, s][None]
            for a in range(4):
                d = F(f'd500_{self.ARM[a]}', X)[0]; q = F(f'q_{self.ARM[a]}', X)[0]
                tot += w[0] * ((np.log1p(d) - np.log1p(self.Td[k, a])) / SD_D) ** 2 + w[1] * ((np.log1p(q) - le[a] - np.log1p(self.Tq[k, a])) / SD_Q) ** 2
                if self.Tv[k, a] > 0:
                    r = (np.log(s[a] * self.BASE[a]) - np.log(self.Tv[k, a])) / SD_V
                    tot += w[2] * (min(r, 0) ** 2 if k == 3 else r ** 2)
            tot += 1e4 * (np.clip(lns[k] - np.log(self.VHI), 0, None) ** 2 + np.clip(np.log(self.VLO) - lns[k], 0, None) ** 2).sum()
        return tot

    def cari(self, w, n_awal=6):
        best = None
        for seed in range(n_awal):
            rng = np.random.default_rng(seed); z0 = np.r_[np.log(self.VLO) + rng.random(4) * 0.5, np.log(0.3 + rng.random(12)), np.zeros(4)]
            r = minimize(self.J, z0, args=(w,), method='Powell', options=dict(maxiter=40000, xtol=1e-5, ftol=1e-8))
            if best is None or r.fun < best.fun:
                best = r
        return self.urai(best.x), best.fun

    def sampel_theta(self, N=20000, seed=7):
        rng = np.random.default_rng(seed); TH = K.LO + rng.random((N, 10)) * (K.HI - K.LO); TH[:, 0] = np.round(TH[:, 0])
        m = (TH[:, 0] == 1) & (TH[:, 2] < 10); TH[m, 2] = 10 + TH[m, 2] / 2
        return TH

    def ketersediaan(self, S0, D800, TH):
        av, PRED = [], {}
        for k, kn in enumerate(self.KEL):
            X = np.column_stack([TH, np.tile(S0[k], (len(TH), 1))])
            PRED[kn] = {o: self.F(o, X) for o in [f'{f}_{a}' for f in ('d500', 'q', 'd50') for a in self.ARM]}
            for i, a in enumerate(self.ARM):
                d = PRED[kn][f'd500_{a}']; dref = self.F(f'd500_{a}', np.r_[self.th_ref, S0[k]][None])[0]
                av.append(dict(kelas=kn, lengan=a, skala=S0[k, i], volume=S0[k, i] * self.BASE[i],
                               di_batas_LHS=bool(S0[k, i] >= self.VHI[i] * 0.99 or S0[k, i] <= self.VLO[i] * 1.01), tundaan_target=self.Td[k, i],
                               tundaan_theta_tengah=dref, pita_theta_p2_5=np.percentile(d, 2.5), pita_theta_p97_5=np.percentile(d, 97.5),
                               target_dalam_pita=bool(np.percentile(d, 2.5) <= self.Td[k, i] <= np.percentile(d, 97.5)),
                               run_LHS_dekat_15pct=int((np.abs(D800[f'volume_scale_{i + 1}'] / S0[k, i] - 1) < 0.15).sum())))
        return pd.DataFrame(av), PRED

    def perilaku_dari_kondisi(self, PRED, TH):
        x = np.array([np.mean([np.log(self.Td[k, i] / (K.SIKLUS_S * (1 - K.HIJAU_S[a] / K.SIKLUS_S) ** 2 / 2)) for i, a in enumerate(self.ARM)])
                      for k in range(4)])
        post = []
        for k, kn in enumerate(self.KEL):
            ll = np.zeros(len(TH))
            for i, a in enumerate(self.ARM):
                ll += -0.5 * ((np.log1p(PRED[kn][f'd500_{a}']) - np.log1p(self.Td[k, i])) / SD_D) ** 2
            w = np.exp(ll - ll.max()); w /= w.sum(); ess = 1 / (w ** 2).sum()
            for j, p in enumerate(K.PAR):
                mu = (w * TH[:, j]).sum(); sd = np.sqrt((w * (TH[:, j] - mu) ** 2).sum())
                post.append(dict(kelas=kn, x_lndelta=x[k], parameter=p, rerata=mu, sd=sd, rerata_prior=TH[:, j].mean(), sd_prior=TH[:, j].std(), ESS=ess))
        return pd.DataFrame(post)

    @staticmethod
    def kemiringan(PO, tanpa_lenggang=True):
        PO = PO[PO.kelas != 'lenggang'] if tanpa_lenggang else PO; rows = []
        for p in K.PAR:
            s = PO[PO.parameter == p]; wt = 1 / s.sd ** 2; xb = (wt * s.x_lndelta).sum() / wt.sum()
            b = (wt * (s.x_lndelta - xb) * s.rerata).sum() / (wt * (s.x_lndelta - xb) ** 2).sum(); se = np.sqrt(1 / (wt * (s.x_lndelta - xb) ** 2).sum())
            rows.append(dict(parameter=p, kemiringan_per_ln_delta=b, se=se, z=b / se, geser_maks_per_sd=(s.rerata.max() - s.rerata.min()) / s.sd.mean()))
        return pd.DataFrame(rows).sort_values('z', key=np.abs, ascending=False)

    def kondisi_dari_perilaku(self, S0, n=4096, seed=11):
        rng = np.random.default_rng(seed); so = []
        for k, kn in enumerate(self.KEL):
            A, B = K.LO + rng.random((n, 10)) * (K.HI - K.LO), K.LO + rng.random((n, 10)) * (K.HI - K.LO)
            f = lambda Th: np.mean([np.log(self.F(f'd500_{a}', np.column_stack([Th, np.tile(S0[k], (len(Th), 1))]))) for a in self.ARM], 0)
            fA, fB = f(A), f(B); V = np.var(np.r_[fA, fB])
            for j, p in enumerate(K.PAR):
                AB = A.copy(); AB[:, j] = B[:, j]; fAB = f(AB)
                so.append(dict(kelas=kn, parameter=p, ST=0.5 * np.mean((fA - fAB) ** 2) / V, S1=np.mean(fB * (fAB - fA)) / V, sd_ln_delta=np.sqrt(V)))
        return pd.DataFrame(so)
