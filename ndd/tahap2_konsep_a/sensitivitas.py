# -*- coding: utf-8 -*-
"""Langkah 10: pengaruh parameter -- Sobol global dan bersyarat kelas pada surrogate, PRCC langsung dari VISSIM, Olden.

Sobol (naskah Pers. sobol): Y = ln(1 + y^); penaksir Saltelli (S1) dan Jansen (ST) dengan matriks A, B, A_B^(i),
pemusatan keluaran, selang kepercayaan bootstrap 200 kali. Transformasi U(0,1) -> masukan mengikuti aturan desain LHS:
P1 = floor(1 + 10 U) (bulat 1..10); bila P1 = 1, P3 dipetakan ke 10..20 m (batasan D4).
Bersyarat kelas: permintaan ditetapkan pada median titik LHS yang kelas lengannya k (kelas dari delta ramalan surrogate
pada theta tengah rentang), theta diambil seragam 4.096 sampel dasar.
PRCC: korelasi parsial peringkat langsung pada keluaran VISSIM per kelas, kovariat permintaan lengan sendiri dan dummy lengan.
Olden: jumlah W1 x w2 per masukan, rerata lima anggota.
Sumber asli: bagian D-H p2_12_analisis_v3_20261209.py. Urutan pemakaian generator acak sama dengan aslinya
(satu generator default_rng(20261210) untuk Sobol global lalu Sobol bersyarat Barat..Selatan x lenggang..jenuh).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .. import konfigurasi as K

LO14 = np.r_[K.LO, K.SKALA_LO]; HI14 = np.r_[K.HI, K.SKALA_HI]
SKALA = [f'volume_scale_{i}' for i in range(1, 5)]
MASUKAN = K.PAR + SKALA
TH_TENGAH = np.array([5, 225, 10, 135, 10, 1.5, 5, 0.65, 0.6, 2.75])     # theta tengah rentang (P1 dibulatkan ke 5)
AMBANG_DELTA_SURROGATE = [1.0, 3.04, 4.88]                               # kelas dari delta VISSIM/surrogate: lenggang|normal|padat|jenuh


def tundaan_seragam_webster():
    """Penyebut delta: tundaan seragam Webster pada arus ~0, C (1 - g/C)^2 / 2 (s)."""
    return {a: K.SIKLUS_S * (1 - K.HIJAU_S[a] / K.SIKLUS_S) ** 2 / 2 for a in K.ARM}


def kelas_dari_delta(delta, ambang=AMBANG_DELTA_SURROGATE):
    return np.array(K.KEL)[np.searchsorted(ambang, delta, side='right')]


def kelas_lhs(df, fin):
    """Kolom delta_ref_, kelas_ (surrogate pada theta tengah) dan delta_vissim_, kelas_vissim_ per lengan."""
    den = tundaan_seragam_webster(); df = df.copy(); n = len(df)
    Xref = np.hstack([np.tile(TH_TENGAH, (n, 1)), df[SKALA].values])
    for a in K.ARM:
        df[f'delta_ref_{a}'] = fin[f'd500_{a}'].predict(Xref) / den[a]; df[f'kelas_{a}'] = kelas_dari_delta(df[f'delta_ref_{a}'].values)
        df[f'delta_vissim_{a}'] = df[f'd500_{a}'] / den[a]; df[f'kelas_vissim_{a}'] = kelas_dari_delta(df[f'delta_vissim_{a}'].values)
    return df


def cakupan_target_google(df, goo):
    """Jumlah titik LHS per lengan x kelas yang tundaan/antreannya di dalam IQR target Google (Tabel kelas)."""
    cak = []
    for a in K.ARM:
        for k in K.KEL:
            g = goo[(goo.lengan == a) & (goo.kelas == k)].iloc[0]
            inD = df[f'd500_{a}'].between(g.tundaan_p25, g.tundaan_p75); inQ = df[f'q_{a}'].between(g.antrean_p25, g.antrean_p75)
            cak.append(dict(lengan=a, kelas=k, n_kelas_ref=int((df[f'kelas_{a}'] == k).sum()), n_kelas_vissim=int((df[f'kelas_vissim_{a}'] == k).sum()),
                            tundaan_google_p25=g.tundaan_p25, tundaan_google_p75=g.tundaan_p75, n_tundaan_dalam_IQR=int(inD.sum()),
                            antrean_google_p25=g.antrean_p25, antrean_google_p75=g.antrean_p75, n_antrean_dalam_IQR=int(inQ.sum()),
                            n_keduanya=int((inD & inQ).sum())))
    return pd.DataFrame(cak)


def T(U):
    """U ~ U(0,1)^D (D = 10 atau 14) -> masukan VISSIM dengan aturan P1 bulat dan D4."""
    D = U.shape[1]
    Xs = LO14[:D] + U * (HI14[:D] - LO14[:D]); Xs[:, 0] = np.minimum(np.floor(1 + U[:, 0] * 10), 10)
    m = Xs[:, 0] == 1; Xs[m, 2] = 10 + U[m, 2] * 10
    return Xs


def sobol(f, D, N, rng, nboot=200):
    """Indeks Sobol S1 (Saltelli 2010) dan ST (Jansen 1999) untuk keluaran berganda f(U) -> (N, keluaran)."""
    A, B = rng.random((N, D)), rng.random((N, D)); fA, fB = f(A), f(B)
    fAB = np.stack([f(np.where(np.arange(D)[None, :] == i, B, A)) for i in range(D)])
    fA0 = fA.copy(); mu = np.mean(np.concatenate([fA, fB]), axis=0); fA, fB, fAB = fA - mu, fB - mu, fAB - mu

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[:, ix]; V = np.var(np.concatenate([a, b]), axis=0)
        return np.mean(b[None] * (ab - a[None]), axis=1) / V, 0.5 * np.mean((a[None] - ab) ** 2, axis=1) / V, V
    S1, ST, V = est(np.arange(N)); bs = [est(rng.integers(0, N, N)) for _ in range(nboot)]
    q = lambda i: np.percentile([b_[i] for b_ in bs], [2.5, 97.5], axis=0)
    return dict(S1=S1, ST=ST, V=V, S1ci=q(0), STci=q(1), A=A, fA=fA0)


def sobol_global(fin, keluaran, rng, N=8192):
    """Sobol seluruh ruang desain (14 masukan) untuk 12 keluaran."""
    g = sobol(lambda U: np.column_stack([fin[o].tlog(T(U)) for o in keluaran]), 14, N, rng)
    sg = []
    for j, o in enumerate(keluaran):
        for i, k in enumerate(MASUKAN):
            sg.append(dict(keluaran=o, masukan=k, S1=g['S1'][i, j], S1_lo=g['S1ci'][0][i, j], S1_hi=g['S1ci'][1][i, j],
                           ST=g['ST'][i, j], ST_lo=g['STci'][0][i, j], ST_hi=g['STci'][1][i, j], var_ln=g['V'][j]))
    return pd.DataFrame(sg)


def dstar(Xt):
    """Jarak aman efektif d* = P8 + (P9 + 0,5 P10) sqrt(5) (m), pada kecepatan acuan sqrt(v) = sqrt(5)."""
    return Xt[:, 7] + (Xt[:, 8] + 0.5 * Xt[:, 9]) * np.sqrt(5.0)


def sobol_bersyarat_kelas(df, fin, rng, N=4096, n_min=5):
    """Sobol bersyarat kelas, pengaruh utama kuartil, elastisitas d*, kurva tundaan-d* dan permintaan wakil.

    Hasil dict tabel: permintaan_wakil, sobol_kelas, pengaruh_utama, elastisitas_dstar, kurva_dstar.
    """
    sk, me, el, cur, sdem = [], [], [], [], []
    for a in K.ARM:
        oo = [f'd500_{a}', f'd50_{a}', f'q_{a}']
        for k in K.KEL:
            sel = df[f'kelas_{a}'] == k
            if sel.sum() < n_min:
                continue
            s = df.loc[sel, SKALA].median().values; sdem.append(dict(lengan=a, kelas=k, n=int(sel.sum()), **dict(zip(SKALA, s))))
            f = lambda U, s=s, oo=oo: np.column_stack([fin[o].tlog(np.hstack([T(U), np.tile(s, (len(U), 1))])) for o in oo])
            r_ = sobol(f, 10, N, rng)
            for j, o in enumerate(oo):
                for i, p_ in enumerate(K.PAR):
                    sk.append(dict(lengan=a, kelas=k, keluaran=o.split('_')[0], parameter=p_, S1=r_['S1'][i, j], ST=r_['ST'][i, j],
                                   ST_lo=r_['STci'][0][i, j], ST_hi=r_['STci'][1][i, j], var_ln_theta=r_['V'][j]))
            Xt = T(r_['A']); ds = dstar(Xt); yv = np.expm1(r_['fA'])
            for i, p_ in enumerate(K.PAR):
                hi_, lo_ = r_['A'][:, i] > 0.75, r_['A'][:, i] < 0.25
                me.append(dict(lengan=a, kelas=k, parameter=p_, **{f'efek_{o.split("_")[0]}': yv[hi_, j].mean() - yv[lo_, j].mean() for j, o in enumerate(oo)}))
            for j, o in enumerate(oo):
                lr = stats.linregress(ds, r_['fA'][:, j])
                el.append(dict(lengan=a, kelas=k, keluaran=o.split('_')[0], median_ramalan=float(np.median(yv[:, j])), kemiringan_ln_per_m=lr.slope,
                               R2_dstar=lr.rvalue ** 2, sd_ln_theta=float(np.sqrt(r_['V'][j]))))
            bins = np.quantile(ds, np.linspace(0, 1, 13))
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mk = (ds >= b0) & (ds <= b1)
                cur.append(dict(lengan=a, kelas=k, dstar_tengah=ds[mk].mean(), d500=yv[mk, 0].mean(), q=yv[mk, 2].mean(), d50=yv[mk, 1].mean()))
    return dict(permintaan_wakil=pd.DataFrame(sdem), sobol_kelas=pd.DataFrame(sk), pengaruh_utama=pd.DataFrame(me),
                elastisitas_dstar=pd.DataFrame(el), kurva_dstar=pd.DataFrame(cur))


def prcc(Xc, y, nama, dummies):
    """PRCC tiap kolom Xc terhadap y (peringkat), dengan kolom lain dan dummy sebagai kovariat; uji t dua sisi."""
    Rk = np.column_stack([stats.rankdata(c) for c in Xc.T]); ry = stats.rankdata(y); out = []
    for i, nm in enumerate(nama):
        Z = np.column_stack([np.ones(len(y)), np.delete(Rk, i, axis=1)] + ([dummies] if dummies is not None and dummies.size else []))
        ex = Rk[:, i] - Z @ np.linalg.lstsq(Z, Rk[:, i], rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        r = np.corrcoef(ex, ey)[0, 1]; dof = len(y) - Z.shape[1] - 1; t = r * np.sqrt(dof / max(1 - r ** 2, 1e-12))
        out.append(dict(masukan=nm, PRCC=r, p=2 * stats.t.sf(abs(t), dof), n=len(y)))
    return out


def prcc_vissim_per_kelas(df, n_min=40):
    """PRCC dari keluaran VISSIM (ln(1 + y)) per kelas lengan, gabungan empat lengan (titik-lengan)."""
    long = pd.concat([pd.DataFrame({**{p_: df[p_] for p_ in K.PAR}, 's_sendiri': df[SKALA[K.ARM.index(a)]], 'lengan': a,
                                    'kelas': df[f'kelas_{a}'], 'd500': df[f'd500_{a}'], 'd50': df[f'd50_{a}'], 'q': df[f'q_{a}']})
                      for a in K.ARM], ignore_index=True)
    pr = []
    for kk in ['semua'] + K.KEL:
        sub = long if kk == 'semua' else long[long.kelas == kk]
        if len(sub) < n_min:
            continue
        dm = pd.get_dummies(sub.lengan, drop_first=True).values.astype(float)
        for yname in ('d500', 'd50', 'q'):
            for r_ in prcc(sub[K.PAR + ['s_sendiri']].values, np.log1p(sub[yname].values), K.PAR + ['s_sendiri'], dm):
                pr.append(dict(kelas=kk, keluaran=yname, **r_))
    return pd.DataFrame(pr)


def olden(fin, keluaran):
    """Kepentingan Olden per keluaran x masukan (rerata lima anggota) dan persen relatif."""
    ol = []
    for o in keluaran:
        I = np.mean([nn.coefs_[0] @ nn.coefs_[1][:, 0] for nn in fin[o].nets], axis=0)
        for k, v in zip(MASUKAN, I):
            ol.append(dict(keluaran=o, masukan=k, olden=v, relatif_pct=100 * v / np.abs(I).sum()))
    return pd.DataFrame(ol)


def peran_neuron(ens, X):
    """Peran 8 neuron anggota pertama satu ensembel: tiga masukan terbesar, bobot keluar, porsi tanh jenuh."""
    nn0 = ens.nets[0]; Aact = (X - ens.mx) / ens.sx @ nn0.coefs_[0] + nn0.intercepts_[0]; roles = []
    for j in range(nn0.coefs_[0].shape[1]):
        w = nn0.coefs_[0][:, j]; top = np.argsort(-np.abs(w))[:3]
        roles.append(dict(neuron=j + 1, w2=nn0.coefs_[1][j, 0], b1=nn0.intercepts_[0][j], masukan_utama='; '.join(f'{MASUKAN[t]} {w[t]:+.2f}' for t in top),
                          frac_jenuh_tanh=float(np.mean(np.abs(Aact[:, j]) > 1.5)), a_median=float(np.median(Aact[:, j]))))
    return pd.DataFrame(roles)


def uji_silang(me, sk, pr):
    """Arah pengaruh surrogate (efek kuartil) lawan PRCC VISSIM per keluaran x kelas.

    Hasil (tabel, ringkas): ringkas berisi jumlah efek nyata (p < 0,05), arah sama, dan Spearman |PRCC| lawan ST.
    """
    us, rk = [], []
    for yname, kol in (('d500', 'efek_d500'), ('q', 'efek_q'), ('d50', 'efek_d50')):
        for k in K.KEL:
            e_ = me[me.kelas == k].groupby('parameter')[kol].mean().reindex(K.PAR)
            st_ = sk[(sk.kelas == k) & (sk.keluaran == yname)].groupby('parameter').ST.mean().reindex(K.PAR)
            p_ = pr[(pr.kelas == k) & (pr.keluaran == yname)].set_index('masukan').reindex(K.PAR)
            if p_.PRCC.isna().all():
                continue
            nyata = p_.p < 0.05; cocok = (np.sign(e_) == np.sign(p_.PRCC))[nyata]
            rho = stats.spearmanr(st_.values, p_.PRCC.abs().values).correlation
            rk.append(dict(keluaran=yname, kelas=k, n_nyata=int(nyata.sum()), n_arah_sama=int(cocok.sum()), spearman_absPRCC_ST=rho,
                           n_titik_lengan=int(p_.n.iloc[0])))
            for q_ in K.PAR:
                us.append(dict(keluaran=yname, kelas=k, parameter=q_, efek_surrogate=e_[q_], ST_surrogate=st_[q_], PRCC_vissim=p_.PRCC[q_], p_vissim=p_.p[q_]))
    return pd.DataFrame(us), pd.DataFrame(rk)
