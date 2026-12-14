# -*- coding: utf-8 -*-
"""Langkah 13-14: run ulang VISSIM (5 benih) dan validasi parameter terbaik tahap II, III, IV pada 20 set sintetis.

Kriteria langkah 14 (tidak diubah): MAPE <= 15 %, R2 > 0,85, Theil U < 0,2 atas 12 sel kelas normal, padat, jenuh;
kelas lenggang dilaporkan terpisah. Rerata lima benih VISSIM dibandingkan dengan target sel setiap set sintetis
(median berbobot waktu 06.00-20.59 dengan kelas set itu sendiri; tahap I sintetis.target_replikasi).
Operator antrean: indeks antrean Google = exp((ln(1 + q) - ln eta)/gamma) - 1; tahap II memakai bentuk putaran 1
(q / eta, gamma = 1, eta dari kalibrasi cepat), tahap III median posterior M2 putaran 2, tahap IV median strata P1 = 6.
Pita: model sempurna dengan galat bangkitan per sel dan derau benih run itu (20.000 tarikan, benih 20261214);
pita menggambarkan data dan tidak menggantikan kriteria.
Sumber asli: p3eval.py dan sel notebook 107, 108, 112 (14 Des 2026).
"""
import json

import numpy as np
import pandas as pd

from .. import konfigurasi as K

EVK = ['normal', 'padat', 'jenuh']
EV = [(a, k) for k in EVK for a in K.ARM]; LG = [(a, 'lenggang') for a in K.ARM]
BASEV = K.VOL_PER_SKALA
OPERATOR_II = (np.log(np.array([0.4152, 0.7126, 0.6839, 0.5165])), np.ones(4))      # eta kalibrasi cepat M0 (putaran 1)
OPERATOR_III = (np.array([-2.230460658305418, -2.1756610717814926, -2.2656620778649823, -2.311982546964604]),   # median posterior M2
                np.array([1.2392611793529054, 1.356993314155182, 1.376449163691846, 1.29133468768709]))       # putaran 2 (13 Des)
SUMBER_RUN = {'II': ('II_putaran1_verifikasi_40run', 'hasil_verifikasi.jsonl', 'M0'), 'III': ('IV_l13_putaran2_100run', 'hasil_profilB.jsonl', 'B5_akhir'),
              'IV': ('IV_l13_putaran3_60run', 'hasil_profilB.jsonl', 'M0')}
NAMA = {'II': 'Tahap II: kalibrasi cepat DE M0 (putaran 1)', 'III': 'Tahap III: theta_B pembaca profil (B5)', 'IV': 'Tahap IV: Bayes M0 akhir (putaran 3)'}


def baca_runs(path, kunci='varian'):
    rec = []
    for l in open(path):
        r = json.loads(l); d = r['desain']
        for i, a in enumerate(K.ARM):
            rec.append(dict(grup=d[kunci], kelas=d['kelas'], seed=d['seed'], lengan=a, d500=r['ekstra'][f'dm{9 + i}_s'],
                            q=r['mop'][i]['queue_len'], vol=r['mop'][i]['volume'], vol_input=d[f'volume_scale_{i + 1}'] * BASEV[i]))
    return pd.DataFrame(rec)


def antrean_google(q, ln_eta, gamma):
    return np.expm1((np.log1p(q) - ln_eta) / gamma)


def metr(m, o):
    m, o = np.asarray(m, float), np.asarray(o, float); ok = np.isfinite(m) & np.isfinite(o) & (o > 0); m, o = m[ok], o[ok]
    r = dict(MAPE=100 * np.mean(np.abs(m - o) / o), R2=1 - np.sum((m - o) ** 2) / np.sum((o - o.mean()) ** 2),
             U=np.sqrt(np.mean((m - o) ** 2)) / (np.sqrt(np.mean(m ** 2)) + np.sqrt(np.mean(o ** 2))), sel=int(ok.sum()))
    r['lolos'] = bool(r['MAPE'] <= K.KRITERIA['MAPE'] and r['R2'] > K.KRITERIA['R2'] and r['U'] < K.KRITERIA['U'])
    return r


def rerata_vissim(R, operator):
    """Rerata lima benih per kelas x lengan, indeks antrean (operator) dan galat baku relatif rerata."""
    g = R.groupby(['kelas', 'lengan']); M = g[['d500', 'q', 'vol', 'vol_input']].mean(); sd = g[['d500', 'q', 'vol']].std(); n = g.size()
    le, ga = operator; ai = np.array([K.ARM.index(a) for (_, a) in M.index])
    M['antrean'] = antrean_google(M.q.values, le[ai], ga[ai])
    M['se_d'] = sd.d500 / M.d500 / np.sqrt(n); M['se_q'] = sd.q / M.q / np.sqrt(n) / ga[ai]; M['se_v'] = sd.vol / M.vol / np.sqrt(n); M['n'] = n
    return M


def validasi_tahap(V, TS, TB, operator_II=OPERATOR_II, benih=20261214, nama=NAMA):
    """V: dict tahap -> rerata_vissim; TS: 20 dict target sintetis; TB: target dasar per sel. Hasil (ringkas, per_sel)."""
    V = dict(V); V['II'] = V['II'].copy()
    V['II']['antrean'] = [V['II'].loc[i, 'q'] / np.exp(operator_II[0][K.ARM.index(i[1])]) for i in V['II'].index]   # bentuk putaran 1 (q/eta)
    KOL = {'tundaan': 'd500', 'antrean': 'antrean', 'volume': 'vol'}; SE = {'tundaan': 'se_d', 'antrean': 'se_q', 'volume': 'se_v'}
    sig_syn = {q: np.array([np.std([TS[r][c][q] / TB[c][q] - 1 for r in range(len(TS))]) if TB[c][q] > 0 else 0 for c in EV]) for q in KOL}
    rng = np.random.default_rng(benih); rows, sel = [], []
    for th, M in V.items():
        for q, col in KOL.items():
            m_ = np.array([M.loc[(k, a), col] for a, k in EV])
            d = pd.DataFrame([metr(m_, [TS[r][c][q] for c in EV]) for r in range(len(TS))])
            o_ = np.array([TB[c][q] for c in EV]); se = np.array([M.loc[(k, a), SE[q]] for a, k in EV]); s = np.sqrt(sig_syn[q] ** 2 + se ** 2)
            mm = o_ * np.exp(rng.standard_normal((20000, 12)) * s)
            pm = 100 * np.mean(np.abs(mm - o_) / o_, 1); pr = 1 - ((mm - o_) ** 2).sum(1) / ((o_ - o_.mean()) ** 2).sum()
            pu = np.sqrt(((mm - o_) ** 2).mean(1)) / (np.sqrt((mm ** 2).mean(1)) + np.sqrt((o_ ** 2).mean()))
            rows.append(dict(tahap=th, parameter=nama[th], besaran=q, MAPE_med=d.MAPE.median(), MAPE_min=d.MAPE.min(), MAPE_maks=d.MAPE.max(),
                             R2_med=d.R2.median(), R2_min=d.R2.min(), U_med=d.U.median(), U_maks=d.U.max(), lolos_langkah14=f"{int(d.lolos.sum())}/{len(TS)}",
                             pita_galat_bangkitan_MAPE_p95=100 * np.percentile(np.mean(np.abs(np.exp(rng.standard_normal((20000, 12)) * sig_syn[q]) - 1), 1), 95),
                             pita_gabungan_MAPE_p95=np.percentile(pm, 95), pita_gabungan_R2_p05=np.percentile(pr, 5), pita_gabungan_U_p95=np.percentile(pu, 95),
                             derau_benih_rms_pct=100 * np.sqrt(np.mean(se ** 2))))
            for (a, k), mv in zip(EV, m_):
                sel.append(dict(tahap=th, besaran=q, lengan=a, kelas=k, vissim=mv, target_dasar=TB[(a, k)][q],
                                target_sintetis_min=min(T[(a, k)][q] for T in TS), target_sintetis_maks=max(T[(a, k)][q] for T in TS),
                                galat_pct=100 * (mv / TB[(a, k)][q] - 1)))
        for q, col in [('tundaan', 'd500'), ('antrean', 'antrean')]:
            rows.append(dict(tahap=th, parameter=nama[th] + ' [lenggang]', besaran=q,
                             **{k: v for k, v in metr([M.loc[('lenggang', a), col] for a in K.ARM], [TB[c][q] for c in LG]).items() if k in ('MAPE',)}))
    return pd.DataFrame(rows), pd.DataFrame(sel)


def vissim_satu_vs_per_kelas(R, operator, TS):
    """Sel 112: M0 (satu theta) lawan L, M2 (theta per kelas) di VISSIM terhadap 20 set sintetis."""
    vr = []
    for m in ['M0', 'L', 'M2']:
        M = rerata_vissim(R[R.grup == m], operator[m])
        for q, col in [('tundaan', 'd500'), ('antrean', 'antrean')]:
            mv = [M.loc[(k, a), col] for a, k in EV]; d = pd.DataFrame([metr(mv, [TS[r][c][q] for c in EV]) for r in range(len(TS))])
            vr.append(dict(model=m, theta='satu theta' if m == 'M0' else 'theta per kelas', besaran=q, MAPE_med=d.MAPE.median(), R2_med=d.R2.median(),
                           U_med=d.U.median(), lolos_langkah14=f"{int(d.lolos.sum())}/{len(TS)}"))
    return pd.DataFrame(vr)
