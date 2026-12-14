# -*- coding: utf-8 -*-
"""Tahap I (langkah 1-4): data Google mentah -> proksi, kelas, target, porsi kelas, hujan, 20 set sintetis.

Pakai (dari folder paket):  python jalankan/01_tahap1_data.py
Keluaran: hasil/tahap1/*.csv (atau $NDD_HASIL/tahap1) dan hasil/tahap1/sintesis20_rekaman.npz; uji reproduksi: hasil/uji_reproduksi_tahap1.csv.
Hanya perlu numpy dan pandas; sekitar 10 detik.
"""
import os, sys, json
import numpy as np
import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, PAKET)
from ndd import konfigurasi as K
from ndd.tahap1_data import pemantauan, proksi, target, sintetis
from ndd.uji import Pencatat

HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))      # folder keluaran (bisa dialihkan lewat NDD_HASIL)
D = os.path.join(PAKET, 'data', 'tahap1'); OUT = os.path.join(HASIL, 'tahap1'); os.makedirs(OUT, exist_ok=True)
U = Pencatat('I')

# langkah 1: data mentah dan cakupan pemantauan
raw = pemantauan.baca_mentah_csv(os.path.join(D, 'l01_google_mentah', 'sp_caritas_mentah_20261209.csv'))
raw0 = pemantauan.bersihkan(raw)
U.cek('rekaman mentah', 30191, len(raw), sumber='naskah v8, Monitoring'); U.cek('rekaman bersih', 30177, len(raw0), sumber='naskah v8, Monitoring')
cak = pemantauan.ringkas_cakupan(raw0.assign(lengan=raw0.lengan)); cak.to_csv(os.path.join(OUT, 'cakupan_pemantauan.csv'), index=False)
U.cek('hari dengan V_f malam (min lengan)', 112, cak.hari_dengan_Vf_malam.min(), sumber='naskah v8, Monitoring')

# langkah 2: proksi per rekaman (Pers. 1-3) dan ambang Barat
P = proksi.parameter_lengan()
json.dump({a: {k: v for k, v in p.items() if not isinstance(v, str)} for a, p in P.items()}, open(os.path.join(OUT, 'parameter_lengan.json'), 'w'), indent=1)
Q = proksi.proksi_per_rekaman(raw0, P).reset_index(drop=True)
Q.assign(V_up_kmh=Q.V_up * 3.6, Vf_kmh=Q.Vf * 3.6).drop(columns=['V_up', 'Vf', 'ser']).round(4).to_csv(os.path.join(OUT, 'proksi_per_rekaman.csv'), index=False)
S = pd.read_csv(os.path.join(D, 'l02_l03_proksi_kelas_target', 'proksi_per_rekaman_20261209_v2.csv'), parse_dates=['waktu'])
for c in ['tundaan_s', 'antrean_m', 'delta', 'rho', 'vol_inversi_antrean_kend']:
    U.cek(f'proksi {c} (30.177 rekaman)', S[c].values, Q[c].round(4).values, sumber='proksi_per_rekaman_20261209_v2.csv')
U.cek('kelas: rekaman berbeda', 0, int((Q.kelas.values != S.kelas.values).sum()), sumber='proksi_per_rekaman_20261209_v2.csv')
amb = proksi.ambang_delta_setara(Q)
U.cek('ambang delta Barat padat', 3.04, round(amb[0], 2), sumber='README langkah 04'); U.cek('ambang delta Barat jenuh', 4.88, round(amb[1], 2), sumber='README langkah 04')

# langkah 3: target, porsi kelas, hujan
TG = target.target_per_kelas(Q); TG.to_csv(os.path.join(OUT, 'target_per_lengan_kelas_siang_bobotwaktu.csv'), index=False)
TV = pd.read_csv(os.path.join(D, 'l02_l03_proksi_kelas_target', 'target_per_lengan_kelas_siang_bobotwaktu_20261209_v3.csv'))
num = [c for c in TV.columns if c not in ('lengan', 'kelas')]
U.cek('target per lengan x kelas (Tabel 3)', TV[num].values.astype(float), TG[num].values.astype(float), 0.0011, sumber='target ..._v3.csv (pembulatan 3 desimal)')
target.porsi_kelas_per_bulan(Q).to_csv(os.path.join(OUT, 'porsi_kelas_per_bulan_bobotwaktu.csv'))
target.porsi_kelas_per_jam(Q).round(2).to_csv(os.path.join(OUT, 'porsi_kelas_per_jam_bobotwaktu.csv'))
H = pemantauan.baca_open_meteo(os.path.join(D, 'l01_google_mentah', 'open-meteo-2.99S104.78E9m.csv'))
pemantauan.hujan_per_bulan(H).to_csv(os.path.join(OUT, 'hujan_per_bulan_openmeteo.csv'))
C = target.kelas_menurut_hujan(Q, H); C.to_csv(os.path.join(OUT, 'kelas_menurut_hujan_bobotwaktu.csv'), index=False)
C0 = pd.read_csv(os.path.join(D, 'l02_l03_proksi_kelas_target', 'kelas_menurut_hujan_bobotwaktu_20261209_v3.csv'))
U.cek('kelas menurut hujan (Gambar 3E)', C0[[c for c in C0 if c not in ('lengan', 'cuaca')]].values, C[[c for c in C0 if c not in ('lengan', 'cuaca')]].values,
      sumber='kelas_menurut_hujan_..._v3.csv')

# langkah 4: 20 set sintetis
Z = sintetis.set_sintetis(raw0); np.savez_compressed(os.path.join(OUT, 'sintesis20_rekaman.npz'), **Z)
Z0 = np.load(os.path.join(D, 'l04_set_sintetis', 'sintesis20_rekaman_20261214.npz'), allow_pickle=True)
U.cek('set sintetis: maks|beda| numerik 20 replikasi', 0.0,
      max(float(np.nanmax(np.abs(Z[f'{c}_{r}'] - Z0[f'{c}_{r}']))) for r in range(20) for c in ('tundaan_s', 'antrean_m', 'vol_inv')), sumber='sintesis20_rekaman_20261214.npz')
U.cek('set sintetis: kelas berbeda', 0, sum(int((Z[f'kelas_{r}'] != Z0[f'kelas_{r}']).sum()) for r in range(20)), sumber='sintesis20_rekaman_20261214.npz')
U.simpan(os.path.join(HASIL, 'uji_reproduksi_tahap1.csv'))
print('selesai tahap I:', (U.tabel().status != 'berbeda').sum(), 'dari', len(U.tabel()), 'cek lolos')
