# -*- coding: utf-8 -*-
"""Langkah 12: fungsi posterior tanpa JAX -- muat/simpan npz paket, P(P1 = j | y) M0 dari bukti bridge, theta wakil (sel 79)."""
import numpy as np

JG = np.arange(2, 11).astype(float)


def peluang_P1_M0(STR):
    from scipy.special import logsumexp
    LZ = np.array([np.mean(STR[int(j)]['logZ']) for j in JG]); return np.exp(LZ - logsumexp(LZ))


def theta_wakil(STR, L, M2, benih=5):
    """Sel 79: P1, P6, P7 (median) dan permintaan per kelas; M0 = strata P1 = 6 (set yang dijalankan ulang di VISSIM)."""
    rng = np.random.default_rng(benih)

    def tarik(sm):
        S = sm['w'].shape[0] * sm['w'].shape[1]; w = sm['w'].reshape(S, 4, 9)
        jj = np.minimum((rng.random((S, 4, 1)) > np.cumsum(w, 2)).sum(2), 8); u2 = sm['u2'].reshape(S, 4, 2)
        return JG[jj], (u2[:, :, 0] + 1) / 2 * 3, (u2[:, :, 1] + 1) / 2 * 10, sm['lns'].reshape(S, 4, 4)
    TH = {}
    for nm, sm in [('L', L), ('M2', M2)]:
        p1, p6, p7, lns = tarik(sm)
        TH[nm] = dict(P1=np.median(p1, 0), P6=np.median(p6, 0), P7=np.median(p7, 0), S=np.exp(np.median(lns, 0)),
                      PP=np.array([[np.mean(p1[:, k] == j) for j in JG] for k in range(4)]))
    s6 = STR[6]['s']
    TH['M0'] = dict(P1=np.full(4, 6.), P6=np.full(4, np.median((s6['u'][..., 0] + 1) / 2 * 3)), P7=np.full(4, np.median((s6['u'][..., 1] + 1) / 2 * 10)),
                    S=np.exp(np.median(s6['lns'].reshape(-1, 4, 4), 0)))
    return TH


def simpan_npz(path, obj):
    datar = {}
    def turun(o, awal):
        if isinstance(o, dict):
            for k, v in o.items(): turun(v, f'{awal}__{k}' if awal else str(k))
        else:
            datar[awal] = np.asarray(o)
    turun(obj, ''); np.savez_compressed(path, **datar)


def muat_npz(path):
    """Kembalikan dict bersarang dari npz paket (kunci dipisah '__'; kunci angka menjadi int)."""
    z = np.load(path, allow_pickle=True); out = {}
    for k in z.files:
        d = out; bag = [int(b) if b.isdigit() else b for b in k.split('__')]
        for b in bag[:-1]:
            d = d.setdefault(b, {})
        d[bag[-1]] = z[k] if z[k].shape else z[k].item()
    return out
