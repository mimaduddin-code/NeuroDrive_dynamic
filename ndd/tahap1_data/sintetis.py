# -*- coding: utf-8 -*-
"""Langkah 4: set sintetis beku. Galat lognormal disuntikkan pada t50 dan t500 tiap rekaman (sigma per rekaman
~ U(3 %, 7 %), korelasi galat t50-t500 0,5, benih 20261209 + r), lalu dirambatkan lewat proksi yang sama (Pers. 1-3).
Dipakai untuk jangkar permintaan, suku galat rekaman 0,05 pada fungsi kemungkinan, dan validasi langkah 14."""
import numpy as np
import pandas as pd
from .. import konfigurasi as K
from .proksi import proksi_per_rekaman, parameter_lengan
from .pemantauan import bobot_waktu
from .target import kuantil_berbobot


def galat_sintetis(raw0, seed, sigma=K.SIGMA_GALAT, korelasi=K.KORELASI_GALAT):
    """Satu replikasi t50/t500 bergalat. Urutan pengambilan acak: sigma, z1, z2 (sama dengan kode asli)."""
    rng = np.random.default_rng(seed); n = len(raw0)
    s = rng.uniform(*sigma, size=n); z1 = rng.standard_normal(n)
    z2 = korelasi * z1 + np.sqrt(1 - korelasi ** 2) * rng.standard_normal(n)
    out = raw0.copy(); out['t50'] = raw0.t50 * np.exp(s * z1); out['t500'] = raw0.t500 * np.exp(s * z2); out['sigma_galat'] = s
    return out


def set_sintetis(raw0, R=K.R_SINTETIS, seed0=K.SEED_SINTETIS, P=None, ambang_barat=K.AMBANG_DELTA_BARAT_SINTETIS):
    """R replikasi. Keluaran dict kunci tundaan_s_r, antrean_m_r, vol_inv_r, kelas_r (sama dengan berkas
    sintesis20_rekaman_20261214.npz), urutan baris = urutan proksi_per_rekaman(raw0)."""
    P = P or parameter_lengan(); Z = {}
    for r in range(R):
        S = proksi_per_rekaman(galat_sintetis(raw0, seed0 + r), P, ambang_barat)
        Z[f'tundaan_s_{r}'] = S.tundaan_s.values; Z[f'antrean_m_{r}'] = S.antrean_m.values
        Z[f'vol_inv_{r}'] = S.vol_inversi_antrean_kend.values; Z[f'kelas_{r}'] = S.kelas.values.astype(object)
    return Z


def target_replikasi(Z, rujukan, R=K.R_SINTETIS, sel=None):
    """Target sel tiap replikasi: median berbobot waktu pukul 06.00-20.59 dengan kelas replikasi itu sendiri.
    `rujukan`: DataFrame lengan, waktu berurutan sama dengan baris Z. Keluaran: list (per replikasi) dict
    {(lengan, kelas): dict(tundaan, antrean, volume, n)}."""
    w = bobot_waktu(rujukan).values; h = rujukan.waktu.dt.hour.values
    siang = (h >= K.JAM_SIANG[0]) & (h < K.JAM_SIANG[1]); lg = rujukan.lengan.values
    sel = sel or [(a, k) for k in K.KEL for a in K.ARM]; TS = []
    for r in range(R):
        kel = Z[f'kelas_{r}']; d = {}
        for (a, k) in sel:
            m = siang & (lg == a) & (kel == k)
            d[(a, k)] = dict(tundaan=kuantil_berbobot(Z[f'tundaan_s_{r}'][m], w[m]), antrean=kuantil_berbobot(Z[f'antrean_m_{r}'][m], w[m]),
                             volume=kuantil_berbobot(Z[f'vol_inv_{r}'][m], w[m]), n=int(m.sum()))
        TS.append(d)
    return TS
