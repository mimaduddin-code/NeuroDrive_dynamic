# -*- coding: utf-8 -*-
"""Langkah 5: desain Latin hypercube 800 titik (14 dimensi) dengan batasan D4.

Rentang sama dengan paper 1 (P1 1-10 bulat, P2 50-400 m, P3 0-20 m, P4 20-250 m, P5 0-20 m, P6 0-3 s, P7 0-10 %,
P8 0,3-1,0 m, P9 0,2-1,0, P10 0,5-5,0; skala permintaan 0,6 sampai 4,18 / 8,30 / 4,72 / 3,51).
P1 = floor(1 + 10 u) (strata seragam). D4: bila P1 = 1 dan P3 < 10 m, P3 := 10 + P3/2 (P3 dipetakan ke 10-20 m).
Satu replikasi per titik, RandSeed 42 (Common Random Numbers), periode 3.600 s, pemanasan 900 s.
Sumber asli: sel notebook cloud 26 (9 Des 2026), berkas desain_lhs800_seed20261209.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .. import konfigurasi as K

RENTANG = {**{p: (lo, hi) for p, lo, hi in zip(K.PAR, K.LO, K.HI)},
           **{f'volume_scale_{i + 1}': (lo, hi) for i, (lo, hi) in enumerate(zip(K.SKALA_LO, K.SKALA_HI))}}


def desain_lhs(n=800, seed=20261209, awalan='p2lhs'):
    kol = list(RENTANG)
    u = qmc.LatinHypercube(d=len(kol), seed=seed).random(n)
    D = pd.DataFrame({k: RENTANG[k][0] + u[:, i] * (RENTANG[k][1] - RENTANG[k][0]) for i, k in enumerate(kol)})
    D['P1'] = np.floor(1 + u[:, 0] * 10).clip(1, 10).astype(int)
    m = (D.P1 == 1) & (D.P3 < 10); D.loc[m, 'P3'] = 10 + D.loc[m, 'P3'] / 2
    D.insert(0, 'run_id', [f'{awalan}{i + 1:04d}' for i in range(n)])
    return D.round(4)


def langgar_d4(D):
    """Jumlah titik yang melanggar D4 (P1 < 2 dan P3 < 10 m); harus 0."""
    return int(((D.P1 < 2) & (D.P3 < K.D4_P3_MIN)).sum())


def desain_verifikasi(kandidat, benih=(42, 43, 44, 45, 46), awalan='p2ver'):
    """Run verifikasi: setiap baris kandidat (model x kelas) x lima benih (putaran 1: 8 x 5 = 40 run)."""
    rows = []
    for _, r in kandidat.iterrows():
        for s in benih:
            rows.append(dict(run_id=f'{awalan}_{r.model}_{r.kelas}_s{s}', model=r.model, kelas=r.kelas, seed=s,
                             **{k: r[k] for k in RENTANG}))
    return pd.DataFrame(rows)
