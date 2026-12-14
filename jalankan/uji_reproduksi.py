# -*- coding: utf-8 -*-
"""Gabungan uji reproduksi semua tahap: hasil/uji_reproduksi.csv dan hasil/UJI_REPRODUKSI.md.

Jalankan setelah 01, 02, 02b, 03, 04. Membaca hasil/uji_reproduksi_tahap*.csv (setiap baris: besaran, nilai asli dari berkas
hasil 9-14 Des 2026 atau naskah v8, nilai tulis ulang, selisih, toleransi, status) dan menulis ringkasan per tahap.
Status: sama (selisih <= 1e-9), dalam toleransi, berbeda. Toleransi langkah acak (keputusan rencana 14 Des): R2 surrogate
+-0,005; MAPE +-0,3 poin; median posterior +-1 galat Monte Carlo; validasi dan Sobol berbenih identik (atau 1e-4 bila
posterior tersimpan float32).
"""
import glob
import os
import sys

import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))
f = sorted(glob.glob(os.path.join(HASIL, 'uji_reproduksi_tahap*.csv')))
# NUTS ulang (NDD_SURR=1 NDD_NUTS=1, keluaran di hasil/nuts_ulang/) menggantikan uji tahap IV jalur cepat bila ada
_n = os.path.join(HASIL, 'nuts_ulang', 'uji_reproduksi_tahap4.csv')
if os.path.exists(_n): f = [x for x in f if not x.endswith('uji_reproduksi_tahap4.csv')] + [_n]
if not f:
    sys.exit('belum ada hasil/uji_reproduksi_tahap*.csv: jalankan dulu jalankan/01..04')
T = pd.concat([pd.read_csv(x).assign(berkas=os.path.relpath(x, HASIL).replace(os.sep, '/')) for x in f], ignore_index=True)
T.to_csv(os.path.join(HASIL, 'uji_reproduksi.csv'), index=False)
R = T.groupby('tahap').status.value_counts().unstack(fill_value=0).reindex(columns=['sama', 'dalam toleransi', 'berbeda'], fill_value=0)
md = ['# Uji reproduksi paket NeuroDrive Dinamis', '', f'{len(T)} cek dari {len(f)} berkas.', '', '| Tahap | sama | dalam toleransi | berbeda |',
      '| --- | --- | --- | --- |']
md += [f'| {t} | {r["sama"]} | {r["dalam toleransi"]} | {r["berbeda"]} |' for t, r in R.iterrows()]
md += ['', '## Cek yang tidak identik', '', '| Tahap | Besaran | Asli | Tulis ulang | Selisih | Toleransi | Status | Sumber |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
e = lambda v: str(v).replace('|', '\\|')      # pipa di dalam sel tabel Markdown
for _, r in T[T.status != 'sama'].iterrows():
    md.append(f'| {e(r.tahap)} | {e(r.besaran)} | {e(r.asli)} | {e(r.tulis_ulang)} | {r.selisih_maks:.3g} | {r.toleransi:g} | {r.status} | {e(r.sumber_asli)} |')
open(os.path.join(HASIL, 'UJI_REPRODUKSI.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
print(R.to_string()); print('total', len(T), 'cek;', T.status.value_counts().to_dict())
