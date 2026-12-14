# -*- coding: utf-8 -*-
"""Langkah B1: desain kampanye konsep B, 300 set x 4 kelas = 1.200 run (README kampanye_profilB300_20261211).

Setiap set satu theta (P1-P10, LHS 300 titik pada rentang LHS800; P1 bulat 1..10, 30 set per nilai; aturan D4 sama dengan
LHS800) yang dijalankan pada empat tingkat permintaan. Permintaan = jangkar tiga target (set sintetis 06.00-22.59) x
lognormal sigma 0,25, diurutkan naik per lengan dari lenggang ke jenuh, dipotong ke rentang LHS. Satu benih per set
(1001-1300). Urutan set: titik terjauh, agar setiap kelipatan 10 set menyebar di ruang desain.
CATATAN: skrip pembangkit asli (akun Team, 11 Des 2026) tidak tersimpan. desain_b300 di bawah disusun dari README dan
TIDAK identik bit dengan desain_profilB_300set_20261211.csv; berkas asli tetap menjadi desain yang dijalankan. Sifat
desain asli diperiksa dengan cek_desain.
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc

from .. import konfigurasi as K

SKALA = [f'volume_scale_{i}' for i in range(1, 5)]


def cek_desain(D):
    """Sifat yang harus dipenuhi desain B300 (dict nama -> nilai)."""
    th = D.drop_duplicates('set_id').set_index('set_id')
    naik = all((np.diff(D[D.set_id == s].set_index('kelas').loc[K.KEL, SKALA].values, axis=0) >= -1e-9).all() for s in th.index)
    return {'run': len(D), 'set': th.shape[0], 'set per nilai P1 (min, maks)': (int(th.P1.value_counts().min()), int(th.P1.value_counts().max())),
            'pelanggaran D4': int(((th.P1 < 2) & (th.P3 < K.D4_P3_MIN)).sum()),
            'theta sama di empat kelas': bool((D.groupby('set_id')[K.PAR].nunique() == 1).all().all()),
            'permintaan naik lenggang->jenuh': bool(naik),
            'benih 1001..1300, satu per set': bool((D.groupby('set_id').seed.nunique() == 1).all() and th.seed.min() == 1001 and th.seed.max() == 1300),
            'di dalam rentang LHS': bool(((D[K.PAR].values >= K.LO - 1e-9) & (D[K.PAR].values <= K.HI + 1e-9)).all()
                                        and ((D[SKALA].values >= K.SKALA_LO - 1e-9) & (D[SKALA].values <= K.SKALA_HI + 1e-9)).all())}


def desain_b300(jangkar_skala, n=300, seed=20261211, sigma=0.25):
    """Desain B300 yang disusun ulang. jangkar_skala: larik (4 kelas, 4 lengan) skala permintaan jangkar."""
    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=10, seed=seed).random(n)
    th = K.LO + u * (K.HI - K.LO); th[:, 0] = np.repeat(np.arange(1, 11), n // 10)[rng.permutation(n)]
    m = (th[:, 0] == 1) & (th[:, 2] < 10); th[m, 2] = 10 + th[m, 2] / 2
    # urutan titik terjauh pada ruang terbaku
    Z = (th - K.LO) / (K.HI - K.LO); urut = [0]; dmin = np.linalg.norm(Z - Z[0], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(dmin)); urut.append(j); dmin = np.minimum(dmin, np.linalg.norm(Z - Z[j], axis=1))
    th = th[urut]; rows = []
    for i in range(n):
        S = np.sort(np.clip(jangkar_skala * np.exp(sigma * rng.standard_normal((4, 4))), K.SKALA_LO, K.SKALA_HI), axis=0)
        for k, kel in enumerate(K.KEL):
            rows.append(dict(run_id=f'p2pB_s{i + 1:03d}_k{k + 1}_{kel}', set_id=i + 1, kelas=kel, seed=1001 + i,
                             **{p: round(float(v), 4) for p, v in zip(K.PAR, th[i])}, **{s: round(float(v), 4) for s, v in zip(SKALA, S[k])}))
    D = pd.DataFrame(rows); D['P1'] = D.P1.astype(int)
    return D
