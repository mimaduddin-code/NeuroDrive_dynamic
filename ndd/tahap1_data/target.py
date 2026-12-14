# -*- coding: utf-8 -*-
"""Langkah 3: target kalibrasi per lengan x kelas (median berbobot waktu, pukul 06.00-20.59; Tabel 3) dan porsi kelas."""
import numpy as np
import pandas as pd
from .. import konfigurasi as K
from .pemantauan import bobot_waktu


def kuantil_berbobot(x, w, q=0.5):
    """Kuantil berbobot dengan interpolasi pada titik tengah bobot kumulatif."""
    i = np.argsort(x); x, w = np.asarray(x)[i], np.asarray(w)[i]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(q * w.sum(), c, x))


def tambah_bobot(p):
    """Urutkan per lengan dan waktu, tambahkan kolom bobot_s dan jam."""
    p = p.sort_values(['lengan', 'waktu']).copy()
    p['bobot_s'] = bobot_waktu(p).values; p['jam'] = p.waktu.dt.hour
    return p


def target_per_kelas(proksi, bulat=True):
    """Tabel target (berkas target_per_lengan_kelas_siang_bobotwaktu_20261209_v3.csv; Tabel 3 naskah v8).
    bulat=False: nilai tanpa pembulatan (target dasar validasi langkah 14 memakai nilai ini)."""
    p = tambah_bobot(proksi); d = p[(p.jam >= K.JAM_SIANG[0]) & (p.jam < K.JAM_SIANG[1])]
    rows = []
    for (a, k), g in d.groupby(['lengan', 'kelas']):
        w = g.bobot_s.values
        r = dict(lengan=a, kelas=k, n=len(g), hari=g.waktu.dt.date.nunique(), jam_setara=round(w.sum() / 3600, 1))
        for kol, nm in [('antrean_m', 'antrean'), ('tundaan_s', 'tundaan'), ('delta', 'delta'), ('rho', 'rho')]:
            r[f'{nm}_med'] = kuantil_berbobot(g[kol], w, 0.5)
            if nm in ('antrean', 'tundaan'):
                r[f'{nm}_p25'] = kuantil_berbobot(g[kol], w, 0.25); r[f'{nm}_p75'] = kuantil_berbobot(g[kol], w, 0.75)
        r['vol_inv_med'] = kuantil_berbobot(g.vol_inversi_antrean_kend, w, 0.5)
        rows.append(r)
    T = pd.DataFrame(rows)
    T.insert(5, 'porsi_waktu_pct', (T.jam_setara / T.groupby('lengan').jam_setara.transform('sum') * 100).round(1))
    porsi_rek = d.groupby(['lengan', 'kelas']).size() / d.groupby('lengan').size() * 100
    T.insert(6, 'porsi_rekaman_pct', [round(porsi_rek[(a, k)], 1) for a, k in zip(T.lengan, T.kelas)])
    T['kelas'] = pd.Categorical(T.kelas, K.KEL)
    T = T.sort_values(['lengan', 'kelas']).reset_index(drop=True)
    return T.round(3) if bulat else T


def porsi_kelas_per_jam(proksi):
    """Porsi waktu tiap kelas per jam per lengan, berbobot waktu (Gambar 3A-D)."""
    p = tambah_bobot(proksi)
    B = p.groupby(['lengan', 'jam', 'kelas']).bobot_s.sum().unstack().reindex(columns=K.KEL).fillna(0)
    return B.div(B.sum(1), axis=0) * 100


def porsi_kelas_per_bulan(proksi):
    """Porsi waktu kelas per lengan dan bulan, pukul 06.00-20.59, dengan median delta berbobot."""
    p = tambah_bobot(proksi); d = p[(p.jam >= K.JAM_SIANG[0]) & (p.jam < K.JAM_SIANG[1])].copy()
    d['bulan'] = d.waktu.dt.strftime('%Y-%m')
    B = d.groupby(['lengan', 'bulan', 'kelas']).bobot_s.sum().unstack()[K.KEL]
    B = (B.div(B.sum(1), axis=0) * 100).round(1)
    B['hari'] = d.groupby(['lengan', 'bulan']).waktu.apply(lambda s: s.dt.date.nunique())
    B['delta_med'] = d.groupby(['lengan', 'bulan']).apply(lambda g: kuantil_berbobot(g.delta, g.bobot_s, 0.5), include_groups=False).round(2)
    return B


def kelas_menurut_hujan(proksi, hujan):
    """Porsi kelas, median delta, tundaan dan V_up pukul 06.00-20.59 menurut cuaca basah/kering, berbobot waktu
    (berkas kelas_menurut_hujan_bobotwaktu_20261209_v3.csv; Gambar 3E). `hujan`: keluaran pemantauan.baca_open_meteo."""
    p = tambah_bobot(proksi); p['jam_bulat'] = p.waktu.dt.floor('h')
    p = p.merge(hujan[['jam', 'presip_mm', 'basah']].rename(columns={'jam': 'jam_bulat'}), on='jam_bulat', how='left')
    d = p[(p.jam >= K.JAM_SIANG[0]) & (p.jam < K.JAM_SIANG[1]) & p.presip_mm.notna()].copy()
    d['cuaca'] = np.where(d.basah, 'basah', 'kering'); rows = []
    for (a, c), g in d.groupby(['lengan', 'cuaca']):
        w = g.bobot_s; r = dict(lengan=a, cuaca=c, n=len(g), jam_setara=round(w.sum() / 3600, 1))
        for k in K.KEL:
            r[f'{k}_pct'] = round(w[g.kelas == k].sum() / w.sum() * 100, 1)
        r['delta_med'] = kuantil_berbobot(g.delta, w, 0.5); r['tundaan_med_s'] = kuantil_berbobot(g.tundaan_s, w, 0.5)
        r['Vup_med_kmh'] = kuantil_berbobot(g.V_up * 3.6, w, 0.5); rows.append(r)
    return pd.DataFrame(rows).round(2)


def porsi_kelas_cuaca(proksi, basah):
    """Porsi kelas pukul 06.00-20.59 menurut cuaca (Gambar 3E). `basah`: Series boolean berindeks sama dengan proksi
    (presipitasi Open-Meteo >= 0,1 mm pada jam itu atau jam sebelumnya)."""
    p = tambah_bobot(proksi.assign(basah=basah)); d = p[(p.jam >= K.JAM_SIANG[0]) & (p.jam < K.JAM_SIANG[1])]
    B = d.groupby(['lengan', 'basah', 'kelas']).bobot_s.sum().unstack().reindex(columns=K.KEL).fillna(0)
    return B.div(B.sum(1), axis=0) * 100
