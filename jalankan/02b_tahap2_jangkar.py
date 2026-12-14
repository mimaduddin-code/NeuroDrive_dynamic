# -*- coding: utf-8 -*-
"""Tahap II, putaran 1: surrogate 840 run, jangkar permintaan tiga target, dan arah hubungan kondisi-perilaku.

Pakai (dari folder paket):  python jalankan/02b_tahap2_jangkar.py   (NDD_DATA, NDD_HASIL seperti 02_tahap2_konsep_a.py)
Keluaran: hasil/tahap2/jangkar_*.csv, kondisi_dari_perilaku_*.csv, perilaku_dari_kondisi_*.csv; uji reproduksi
hasil/uji_reproduksi_tahap2_jangkar.csv. Sekitar 10-30 menit (Powell 4 varian x 6 titik awal).
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, PAKET)
from ndd import konfigurasi as K
from ndd.tahap2_konsep_a import hasil_vissim as HV, surrogate as S, jangkar as JG
from ndd.uji import Pencatat

DATA = os.environ.get('NDD_DATA', PAKET); HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))
OUT = os.path.join(HASIL, 'tahap2'); CACHE = os.path.join(HASIL, '.cache')
for d in (OUT, CACHE): os.makedirs(d, exist_ok=True)
J0 = os.path.join(DATA, 'data', 'tahap2', 'jangkar_dan_arah'); U = Pencatat('II'); t0 = time.time()
OUTK = S.kolom_keluaran(K.ARM); MASUKAN = K.PAR + [f'volume_scale_{i}' for i in range(1, 5)]

# surrogate 840 run = LHS800 + verifikasi 40 (resep sel 40, bentuk matriks)
V = os.path.join(DATA, 'vissim')
# 800 titik diambil dari data_latih_dan_kelas (seperti sel 40): nilai CSV berbeda <= 6e-14 dari jsonl, dan L-BFGS dengan tol 1e-7
# cukup peka sehingga selisih sekecil itu sudah menghasilkan bobot lain; dengan CSV, surrogate840_ulang tereproduksi identik.
D800 = pd.read_csv(os.path.join(DATA, 'data', 'tahap2', 'l08_l09_surrogate', 'data_latih_dan_kelas_800titik_20261209.csv'))[['run_id'] + MASUKAN + OUTK]
D40 = HV.tabel_lebar(HV.baca_jsonl(os.path.join(V, 'II_putaran1_verifikasi_40run', 'hasil_verifikasi.jsonl')))
D840 = pd.concat([D800, D40], ignore_index=True); U.cek('surrogate 840: jumlah run latih', 840, len(D840), sumber='sel notebook 40')
fc = os.path.join(CACHE, 'surrogate840_matriks.pkl')
FP = pickle.load(open(fc, 'rb')) if os.path.exists(fc) else S.latih_matriks(D840, MASUKAN, OUTK)
pickle.dump(FP, open(fc, 'wb')); F = S.SurrMatriks(FP)
ref = os.environ.get('NDD_SURR840')        # (opsional) surrogate840_ulang.pkl dari cache cloud 13 Des, tidak disertakan di paket
if ref and os.path.exists(ref):
    R8 = pickle.load(open(ref, 'rb'))
    U.cek('surrogate 840: bobot W1 sama dengan surrogate840_ulang.pkl', 0.0, float(max(np.abs(R8[o]['W1'] - FP[o]['W1']).max() for o in OUTK)), sumber='surrogate840_ulang.pkl (sel 40)')

# target set sintetis 06-21 dan jangkar
S_ = pd.read_csv(os.path.join(DATA, 'data', 'tahap1', 'l04_set_sintetis', 'sintesis_galat5pct_seed20261209_v2.csv'), low_memory=False)
T = JG.target_sintetis_siang(S_); T.to_csv(os.path.join(OUT, 'jangkar_permintaan_set_sintetis_siang0621.csv'))
T0 = pd.read_csv(os.path.join(J0, 'jangkar_permintaan_set_sintetis_siang0621_20261211.csv'), index_col=[0, 1])
U.cek('target set sintetis 06-21 (tundaan, antrean, volume)', T0[['tundaan_med', 'antrean_med', 'vinv_med']].values,
      T.reindex(T0.index)[['tundaan_med', 'antrean_med', 'vinv_med']].values, toleransi=1e-6, sumber='jangkar_permintaan_set_sintetis_siang0621_20261211.csv')
jg = JG.Jangkar(F, T); fa = os.path.join(CACHE, 'jangkar_3target.pkl')
if os.path.exists(fa):
    ANK = pickle.load(open(fa, 'rb'))
else:
    ANK = {nm: np.exp(jg.cari(w)[0][0]) for nm, w in JG.VARIAN.items()}; pickle.dump(ANK, open(fa, 'wb'))
print(f'jangkar selesai {time.time() - t0:.0f} s', flush=True)
S0 = ANK['berbobot (tundaan>antrean>volume)']
TH = jg.sampel_theta(); AV, PRED = jg.ketersediaan(S0, D800, TH); AV.to_csv(os.path.join(OUT, 'ketersediaan_jangkar_3target_siang0621.csv'), index=False)
AV0 = pd.read_csv(os.path.join(J0, 'ketersediaan_jangkar_3target_siang0621_20261211.csv'))
pct = 100 * (AV.volume.values / AV0.volume.values - 1); nl = (AV0.kelas != 'lenggang').values
U.cek('volume jangkar normal-jenuh (12 sel): selisih relatif maks (%)', 0.0, float(np.abs(pct[nl]).max()), toleransi=1.0, satuan='%',
      sumber='ketersediaan_jangkar_3target_siang0621_20261211.csv; surrogate 840 akun Team tidak tersimpan')
U.cek('volume jangkar lenggang (4 sel): selisih relatif maks (%)', 0.0, float(np.abs(pct[~nl]).max()), toleransi=1.0, satuan='%',
      sumber='ketersediaan_jangkar_3target_siang0621_20261211.csv; permukaan biaya lenggang datar')
vr = AV.groupby('lengan').volume.agg(['min', 'max']).reindex(K.ARM).round(0)
U.cek('rentang volume jangkar lenggang-jenuh per lengan', [1520, 2233, 1725, 6030, 1218, 2435, 1151, 2679], vr.values.ravel(), toleransi=120,
      satuan='kend/jam', sumber='naskah Demand Anchor')
U.cek('target tundaan di dalam pita theta (16 sel)', AV0.target_dalam_pita.astype(int).values, AV.target_dalam_pita.astype(int).values, toleransi=0,
      sumber='ketersediaan_jangkar_3target_siang0621_20261211.csv')
PO = jg.perilaku_dari_kondisi(PRED, TH); PO.to_csv(os.path.join(OUT, 'perilaku_dari_kondisi_posterior_per_kelas_siang0621.csv'), index=False)
SL = jg.kemiringan(PO, tanpa_lenggang=True); SL.to_csv(os.path.join(OUT, 'perilaku_dari_kondisi_kemiringan_tanpa_lenggang_siang0621.csv'), index=False)
U.cek('|z| maksimum kemiringan theta terhadap ln delta (normal-jenuh)', 0.34, round(SL.z.abs().max(), 2), toleransi=0.3, sumber='naskah Demand Anchor (|z| <= 0,34)')
SO = jg.kondisi_dari_perilaku(S0); SO.to_csv(os.path.join(OUT, 'kondisi_dari_perilaku_sobol_jangkar_siang0621.csv'), index=False)
SO0 = pd.read_csv(os.path.join(J0, 'kondisi_dari_perilaku_sobol_jangkar_siang0621_20261211.csv'))
U.cek('sd ln delta akibat theta (lenggang, normal, padat, jenuh)', SO0.groupby('kelas').sd_ln_delta.first().reindex(K.KEL).round(3).values,
      SO.groupby('kelas').sd_ln_delta.first().reindex(K.KEL).round(3).values, toleransi=0.05, sumber='kondisi_dari_perilaku_sobol_jangkar_siang0621_20261211.csv; naskah 0,07 dan 0,37-0,50')
U.cek('ST ln delta per kelas x parameter (40)', SO0.ST.values, SO.ST.values, toleransi=0.05, sumber='kondisi_dari_perilaku_sobol_jangkar_siang0621_20261211.csv')
U.simpan(os.path.join(HASIL, 'uji_reproduksi_tahap2_jangkar.csv'))
print(f'selesai jangkar dalam {time.time() - t0:.0f} s:', U.tabel().status.value_counts().to_dict())
