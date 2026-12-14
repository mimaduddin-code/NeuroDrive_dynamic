# -*- coding: utf-8 -*-
"""Langkah 6-7 (dan B2, 13): pembaca hasil VISSIM dari berkas jsonl kampanye.

Setiap baris jsonl satu run VISSIM (satu benih, periode 3.600 s, pemanasan 900 s) yang ditulis oleh worker COM:
  desain  : run_id, P1-P10, volume_scale_1..4, dan (kampanye selain LHS800) set_id/model/varian/kelas/seed
  mop     : per lengan (approach): queue_len (antrean rata-rata, m), queue_len_max, delay (s/kend, seksi lama 250 m),
            volume (kend/jam), travel_time (s)
  ekstra  : seksi tambahan paper 2 -- tt5-8/dm5-8 = 50 m terakhir ke garis henti (setara t50 Google),
            tt9-12/dm9-12 = seluruh lengan ke garis henti (setara t500, dibatasi panjang lengan VISSIM);
            ttN_s waktu tempuh (s), ttN_kend jumlah kendaraan, dmN_s tundaan (s/kend).

Nama besaran baku paket (dipakai semua tahap):
  d500 = tundaan seluruh lengan (dm9-12), d50 = tundaan 50 m terakhir (dm5-8), q = antrean rata-rata (QueueCounter),
  q_maks = antrean maksimum, vol = volume keluar (kend/jam), t500/t50 = waktu tempuh seksi yang sama.
"""
import json
import os

import numpy as np
import pandas as pd

from .. import konfigurasi as K

PENDEKAT = {'Kapten A. Rivai': 'Barat', 'Jend. Sudirman Utara': 'Utara', 'Veteran': 'Timur', 'Jend. Sudirman Selatan': 'Selatan'}
SEKSI_50 = dict(Barat=5, Utara=6, Timur=7, Selatan=8)       # nomor TT/DM 50 m (p2_siapkan_jaringan.py)
SEKSI_LENGAN = dict(Barat=9, Utara=10, Timur=11, Selatan=12)  # nomor TT/DM seluruh lengan
SKALA = [f'volume_scale_{i}' for i in range(1, 5)]           # urutan = K.ARM (1 Rivai/Barat, 2 Utara, 3 Veteran/Timur, 4 Selatan)

KAMPANYE = {   # folder di vissim/ -> (berkas jsonl, tahap dan langkah diagram alir v10)
    'II_l06_l07_LHS800_800run': ('hasil_lhs800.jsonl', 'II', '6-7 LHS800'),
    'II_putaran1_verifikasi_40run': ('hasil_verifikasi.jsonl', 'II', 'putaran 1 verifikasi'),
    'III_B2_B300_1200run': ('hasil_profilB.jsonl', 'III', 'B2 kampanye B300'),
    'IV_l13_putaran2_100run': ('hasil_profilB.jsonl', 'IV', '13 putaran 2'),
    'IV_l13_putaran3_60run': ('hasil_profilB.jsonl', 'IV', '13 putaran 3'),
}


def baca_jsonl(path):
    """Daftar rekaman run (dict) dari satu berkas jsonl; baris kosong dilewati."""
    with open(path, encoding='utf-8') as fh:
        return [json.loads(l) for l in fh if l.strip()]


def tabel_lebar(rekaman):
    """Satu baris per run: desain + q_, d500_, d50_ per lengan (bentuk data latih surrogate, langkah 8).

    Sama dengan bagian A p2_12_analisis_v3_20261209.py; baris yang punya nilai kosong dibuang oleh pemanggil (dropna).
    """
    rows = []
    for r in rekaman:
        d = {'run_id': r['run_id'], **{k: r['desain'][k] for k in K.PAR + SKALA}}
        for m in r['mop']:
            d['q_' + PENDEKAT[m['approach']]] = m['queue_len']
        for a in K.ARM:
            d['d500_' + a] = r['ekstra'][f'dm{SEKSI_LENGAN[a]}_s']
            d['d50_' + a] = r['ekstra'][f'dm{SEKSI_50[a]}_s']
        rows.append(d)
    return pd.DataFrame(rows)


def tabel_panjang(rekaman, kampanye=''):
    """Satu baris per run x lengan dengan semua besaran yang tercatat (tabel gabungan dokumentasi)."""
    rows = []
    for r in rekaman:
        des = r['desain']; meta = {k: v for k, v in des.items() if k not in K.PAR + SKALA + ['run_id']}
        mop = {PENDEKAT[m['approach']]: m for m in r['mop']}
        for i, a in enumerate(K.ARM):
            m, e = mop[a], r['ekstra']; s50, sl = SEKSI_50[a], SEKSI_LENGAN[a]
            rows.append(dict(kampanye=kampanye, run_id=r['run_id'], **meta, benih=r.get('benih_dipakai', 42.0), lengan=a,
                             **{p: des[p] for p in K.PAR}, skala_permintaan=des[SKALA[i]],
                             permintaan_kend_jam=des[SKALA[i]] * K.VOL_PER_SKALA[i],
                             d500=e[f'dm{sl}_s'], t500=e[f'tt{sl}_s'], n500=e[f'tt{sl}_kend'],
                             d50=e[f'dm{s50}_s'], t50=e[f'tt{s50}_s'], n50=e[f'tt{s50}_kend'],
                             q=m['queue_len'], q_maks=m['queue_len_max'], vol=m['volume'], d250=m['delay'], t250=m['travel_time'],
                             durasi_run_s=r.get('durasi_s')))
    return pd.DataFrame(rows)


def tabel_gabungan(folder_vissim):
    """Lima kampanye (2.200 run) menjadi satu tabel run x lengan (8.800 baris); kolom tahap dan langkah dari KAMPANYE."""
    out = []
    for kp, (berkas, tahap, langkah) in KAMPANYE.items():
        t = tabel_panjang(baca_jsonl(os.path.join(folder_vissim, kp, berkas)), kp)
        out.append(t.assign(tahap=tahap, langkah=langkah))
    return pd.concat(out, ignore_index=True)


def rerata_benih(panjang, kunci=('kampanye', 'model', 'varian', 'kelas', 'lengan'), kolom=('d500', 'd50', 'q')):
    """Rerata, simpangan baku dan koefisien variasi antarbenih per skenario x lengan (verifikasi dan langkah 13)."""
    kunci = [k for k in kunci if k in panjang.columns]
    g = panjang.groupby(kunci)[list(kolom)]
    m, s = g.mean(), g.std(ddof=1)
    return m.join(s, rsuffix='_sd').join((s / m).add_suffix('_cv')).join(g.size().rename('n_benih')).reset_index()
