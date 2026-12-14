# -*- coding: utf-8 -*-
"""Langkah 2-3: proksi tundaan, antrean dan volume per rekaman (Pers. 1-3) dan kelas kondisi.

Pers. (1)  V_up = L_up/(t500 - t50);  d = t500 - L/V_f
Pers. (2)  L_q = d/(1/V_j - 1/V_f), V_j = L50/t50;  L_q = 0 bila V_j >= 0,5 V_f
Pers. (3)  delta = d/[C(1 - lambda)^2/2];  rho = L_q/L_g,  L_g = (S_o g/3600)(1000/k_j)/n
Kelas (README langkah 04 versi 2): jenuh rho >= 1; padat 0,7 <= rho < 1; di bawah 0,7 lenggang bila delta <= 1, selain
itu normal. Lengan Barat memakai delta dengan ambang setara 3,04 dan 4,88 (fungsi ambang_delta_setara).
"""
import numpy as np
import pandas as pd
from .. import konfigurasi as K


def parameter_lengan(geometri=K.GEOMETRI, siklus=K.SIKLUS_S, hijau=K.HIJAU_S):
    """Parameter per lengan: lambda, S_o, n efektif, kapasitas, skr/kend, tundaan seragam arus-nol, L_g, L."""
    P = {}
    for arm, a in geometri.items():
        We, g, C = a['We'], hijau[arm], siklus
        lam = g / C; So = K.SO_PER_M * We; n = We / K.LEBAR_LAJUR; lv = 1.0 - a['mc'] - a['hv']
        P[arm] = dict(a, g=g, C=C, lam=lam, So=So, n_eff=n, c_smp=So * lam,
                      smp_per_kend=a['mc'] * K.EMP['MC'] + lv * K.EMP['LV'] + a['hv'] * K.EMP['HV'],
                      d_u0=C * (1 - lam) ** 2 / 2,                                    # penyebut delta, s
                      L_hijau=(So * g / 3600) * (1000 / K.KJ) / n,                     # L_g, m
                      L=a['L_up'] + a['L50'])
    return P


def kecepatan_arus_bebas(g, malam=K.JAM_MALAM, min_malam=K.MIN_MALAM):
    """V_f per hari per lengan = median V_up malam (>= `min_malam` rekaman); selain itu median seluruh malam lengan."""
    h = g.waktu.dt.hour; m = (h >= malam[0]) | (h < malam[1]); tgl = g.waktu.dt.normalize()
    agg = g[m].groupby(tgl[m]).V_up.agg(['median', 'size'])
    vf_hari = agg['median'].where(agg['size'] >= min_malam)
    v = tgl.map(vf_hari)
    return v.fillna(g.loc[m, 'V_up'].median()), v.notna()


def proksi_per_rekaman(raw0, P=None, ambang_barat=K.AMBANG_DELTA_BARAT):
    """Proksi per rekaman untuk data bersih (keluaran pemantauan.bersihkan). Kolom tambahan: V_up, Vf, tundaan_s,
    dt50_s, antrean_m, delta, rho, kelas, tiga kandidat volume, dan cek silang hukum Little."""
    P = P or parameter_lengan(); out = []
    for arm, g in raw0.groupby('lengan', sort=False):
        p = P[arm]; g = g.copy()
        g['V_up'] = p['L_up'] / (g.t500 - g.t50)
        g['Vf'], g['Vf_dari_malam_hari_itu'] = kecepatan_arus_bebas(g)
        g['tundaan_s'] = (g.t500 - p['L'] / g.Vf).clip(lower=0)                                   # Pers. (1)
        g['dt50_s'] = (g.t50 - p['L50'] / g.Vf).clip(lower=0)
        Vj = p['L50'] / g.t50; den = 1 / Vj - 1 / g.Vf
        ada = (Vj < K.RASIO_VJ_ANTREAN * g.Vf) & (den > 0)
        g['antrean_m'] = np.clip(np.where(ada, g.tundaan_s / np.where(den > 0, den, 1), 0), 0, p['L'])  # Pers. (2)
        g['delta'] = g.tundaan_s / p['d_u0']; g['rho'] = g.antrean_m / p['L_hijau']                    # Pers. (3)
        g['kelas'] = kelas_kondisi(g.delta.values, g.rho.values, arm, ambang_barat)
        V = np.minimum(g.V_up, g.Vf)
        q_gs = p['n_eff'] * K.KJ * (V * 3.6) * (1 - V / g.Vf)                                        # Greenshields, skr/jam
        jen = g.kelas.isin(['padat', 'jenuh']) if arm == 'Barat' else g.rho >= 1
        g['vol_terbatas_c'] = jen | (q_gs >= p['c_smp'])
        g['vol_greenshields_hulu_kend'] = np.where(jen, p['c_smp'], np.minimum(q_gs, p['c_smp'])) / p['smp_per_kend']
        vol_smp = g.vol_greenshields_hulu_kend * p['smp_per_kend']
        g['antrean_little_m'] = (vol_smp / 3600) * g.tundaan_s * (1000 / K.KJ) / p['n_eff']
        N = g.antrean_m * p['n_eff'] / (1000 / K.KJ)
        q_qi = N / ((p['C'] - p['g']) + N / (p['So'] / 3600)) * 3600
        g['vol_inversi_antrean_kend'] = np.minimum(q_qi, p['c_smp']) / p['smp_per_kend']
        out.append(g)
    return pd.concat(out)


def kelas_kondisi(delta, rho, lengan, ambang_barat=K.AMBANG_DELTA_BARAT):
    """Kelas kondisi per rekaman. Lengan Barat: padat delta >= 3,04 dan jenuh delta >= 4,88 (indeks antreannya datar)."""
    delta, rho = np.asarray(delta), np.asarray(rho)
    if lengan == 'Barat':
        return np.where(delta >= ambang_barat[1], 'jenuh', np.where(delta >= ambang_barat[0], 'padat',
                        np.where(delta <= K.AMBANG_DELTA_LENGGANG, 'lenggang', 'normal')))
    return np.where(rho >= K.AMBANG_RHO[1], 'jenuh', np.where(rho >= K.AMBANG_RHO[0], 'padat',
                    np.where(delta <= K.AMBANG_DELTA_LENGGANG, 'lenggang', 'normal')))


def ambang_delta_setara(df, lengan=('Utara', 'Timur', 'Selatan'), rho=K.AMBANG_RHO, tol=0.05):
    """Ambang delta Barat: median delta tiga lengan lain pada rekaman dengan |rho - 0,7| <= tol dan |rho - 1| <= tol."""
    d = df[df.lengan.isin(lengan)]
    return tuple(float(d.loc[(d.rho - r).abs() <= tol, 'delta'].median()) for r in rho)
