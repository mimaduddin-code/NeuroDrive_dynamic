# -*- coding: utf-8 -*-
"""Tahap III (konsep B, langkah B1-B5): desain B300, pembaca profil (MLP 16), kurva belajar B4, kappa d50, theta_B.

Pakai (dari folder paket):  python jalankan/03_tahap3_konsep_b.py   (NDD_DATA, NDD_HASIL seperti tahap II)
  NDD_POSTERIOR_M2P2  (opsional) berkas posterior M2 putaran 2 (nuts_p1diskret_20261213.pkl, tidak disertakan di paket)
                      dan NDD_SURR840 (surrogate840 bentuk matriks): bila ada, kappa dihitung ulang; bila tidak, kappa diambil
                      dari B5_akhir_kappa_d50_M2P1diskret_20261213.csv.
Keluaran: hasil/tahap3/*.csv; uji reproduksi hasil/uji_reproduksi_tahap3.csv. Sekitar 30-60 menit (pemilihan alpha).
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, PAKET)
from ndd import konfigurasi as K
from ndd.tahap2_konsep_a import hasil_vissim as HV, surrogate as S
from ndd.tahap3_konsep_b import desain as DB, pembaca as PB
from ndd.uji import Pencatat

DATA = os.environ.get('NDD_DATA', PAKET); HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))
D3 = os.path.join(DATA, 'data', 'tahap3'); OUT = os.path.join(HASIL, 'tahap3'); CACHE = os.path.join(HASIL, '.cache')
for d in (OUT, CACHE): os.makedirs(d, exist_ok=True)
U = Pencatat('III'); t0 = time.time()

# B1: desain (berkas asli) dan sifatnya
Dd = pd.read_csv(os.path.join(D3, 'B1_desain_b300', 'desain_profilB_300set_20261211.csv'))
for k, v in DB.cek_desain(Dd).items():
    harap = {'run': 1200, 'set': 300, 'set per nilai P1 (min, maks)': (30, 30), 'pelanggaran D4': 0}.get(k, True)
    U.cek(f'desain B300: {k}', harap if not isinstance(harap, tuple) else list(harap), v if not isinstance(v, tuple) else list(v),
          sumber='README kampanye_profilB300_20261211')

# B2: hasil kampanye
rek = HV.baca_jsonl(os.path.join(DATA, 'vissim', 'III_B2_B300_1200run', 'hasil_profilB.jsonl'))
dj = pd.DataFrame([r['desain'] for r in rek]).set_index('run_id').reindex(Dd.run_id)
U.cek('B300: desain di jsonl = berkas desain (P, skala, benih)', Dd[K.PAR + DB.SKALA + ['seed']].values, dj[K.PAR + DB.SKALA + ['seed']].values.astype(float),
      sumber='desain_profilB_300set_20261211.csv')
U.cek('B300: benih yang dipakai VISSIM = benih desain', 0, int(sum(r['benih_dipakai'] != r['desain']['seed'] for r in rek)), sumber='hasil_profilB.jsonl')
B = PB.data_b300(rek); U.cek('B300: set lengkap 4 kelas', 300, len(B['sets']), sumber='hasil_profilB.jsonl')

# B3-B4: kurva belajar pembaca (gerbang B4)
fk = os.path.join(CACHE, 'tahap3_kurva.pkl')
KV = pickle.load(open(fk, 'rb')) if os.path.exists(fk) else PB.kurva_belajar(B)
pickle.dump(KV, open(fk, 'wb')); KV.to_csv(os.path.join(OUT, 'pembaca_B_kurva_belajar.csv'), index=False)
KV0 = pd.read_csv(os.path.join(D3, 'B5_pembaca_akhir', 'pembaca_B_akhir_kurva_belajar_20261213.csv'))
kol = [c for c in KV0.columns if c.startswith('R2')]
U.cek('kurva belajar pembaca: R2 CV bersama dan per kelas (5 ukuran x 22)', KV0[kol].values, KV[kol].values, toleransi=0.005, sumber='pembaca_B_akhir_kurva_belajar_20261213.csv')
U.cek('alpha terpilih (bersama, per kelas) sama', 1, int((KV0.alpha_b.values == KV.alpha_b.values).all() and (KV0.alpha_k.values == KV.alpha_k.values).all()),
      sumber='pembaca_B_akhir_kurva_belajar_20261213.csv')
r300 = KV.iloc[-1]
U.cek('R2 CV pembaca per kelas P1, P6, P7, P10 (300 set)', [0.21, 0.22, 0.11, 0.36], [round(r300[f'R2k_{p}'], 2) for p in ('P1', 'P6', 'P7', 'P10')],
      toleransi=0.005, sumber='naskah Bayesian Calibration and Concept B')

# B5: kappa d50 dan theta_B pada profil Google
G = pd.read_csv(os.path.join(D3, 'B5_pembaca_akhir', 'profil_google_d50_d500_per_kelas_lengan_0621_20261212.csv')).set_index(['kelas', 'lengan'])
g50 = np.array([[G.loc[(k, a), 'd50_med'] for a in K.ARM] for k in K.KEL]); g500 = np.array([[G.loc[(k, a), 'd500_med'] for a in K.ARM] for k in K.KEL])
KA0 = pd.read_csv(os.path.join(D3, 'B5_pembaca_akhir', 'B5_akhir_kappa_d50_M2P1diskret_20261213.csv'))
post, surr = os.environ.get('NDD_POSTERIOR_M2P2'), os.environ.get('NDD_SURR840')
if post and surr and os.path.exists(post) and os.path.exists(surr):   # resep sel 64: 3.000 sampel posterior M2, benih 3
    HM = pickle.load(open(post, 'rb'))['M2']['s']; F = S.SurrMatriks(pickle.load(open(surr, 'rb')))
    BASE = (K.LO + K.HI) / 2.
    for p, v in K.TETAP.items():
        BASE[K.PAR.index(p)] = v
    JG = np.arange(2, 11).astype(float); rng = np.random.default_rng(3); Sx = HM['w'].shape[0] * HM['w'].shape[1]
    w = HM['w'].reshape(Sx, 4, 9); idx = rng.choice(Sx, 3000, replace=False); jj = np.minimum((rng.random((3000, 4, 1)) > np.cumsum(w[idx], 2)).sum(2), 8)
    u2 = HM['u2'].reshape(Sx, 4, 2)[idx]; lns = HM['lns'].reshape(Sx, 4, 4)[idx]
    th = np.tile(BASE, (3000, 4, 1)); th[:, :, 0] = JG[jj]; th[:, :, 5] = (u2[:, :, 0] + 1) / 2 * 3; th[:, :, 6] = (u2[:, :, 1] + 1) / 2 * 10
    Xs = np.concatenate([th, np.exp(lns)], -1).reshape(-1, 14)
    z50 = np.stack([F.tlog(f'd50_{a}', Xs) for a in K.ARM], -1).reshape(3000, 4, 4)
    KA = PB.kappa_d50(z50, g50); KA.to_csv(os.path.join(OUT, 'kappa_d50.csv'), index=False)
    U.cek('kappa d50 per lengan (dihitung ulang dari posterior M2 putaran 2)', KA0.kappa_median.values, KA.kappa_median.values, toleransi=0.01,
          sumber='B5_akhir_kappa_d50_M2P1diskret_20261213.csv')
    kappa = KA.kappa_median.values
else:
    kappa = KA0.kappa_median.values; print('kappa diambil dari berkas asli (posterior M2 putaran 2 tidak disertakan)')
U.cek('kappa d50 Barat, Utara, Timur, Selatan', [1.68, 1.37, 1.19, 1.96], np.round(kappa, 2), toleransi=0.005, sumber='README B5_akhir_20261213')
ft = os.path.join(CACHE, 'tahap3_thetaB.pkl')
TB = pickle.load(open(ft, 'rb')) if os.path.exists(ft) else PB.theta_b(B, g50, g500, kappa, r300)
pickle.dump(TB, open(ft, 'wb'))
for k in ('bersama', 'per_kelas', 'cakupan'):
    TB[k].to_csv(os.path.join(OUT, f'thetaB_{k}.csv'), index=False)
TK0 = pd.read_csv(os.path.join(D3, 'B5_pembaca_akhir', 'B5_akhir_thetaB_per_kelas_20261213.csv'))
U.cek('theta_B per kelas (40 nilai)', TK0.theta_B.values, TB['per_kelas'].theta_B.values, toleransi=0.01 * (K.HI - K.LO).max(), sumber='B5_akhir_thetaB_per_kelas_20261213.csv')
U.cek('sd antarlipatan pembaca per kelas (40 nilai)', TK0.sd_lipatan.values, TB['per_kelas'].sd_lipatan.values, toleransi=0.05, sumber='B5_akhir_thetaB_per_kelas_20261213.csv')
TA0 = pd.read_csv(os.path.join(D3, 'B5_pembaca_akhir', 'B5_akhir_thetaB_bersama_20261213.csv'))
U.cek('theta_B bersama (10 nilai)', TA0.theta_B.values, TB['bersama'].theta_B.values, toleransi=0.01 * (K.HI - K.LO).max(), sumber='B5_akhir_thetaB_bersama_20261213.csv')
pk = TB['per_kelas'].pivot(index='parameter', columns='kelas', values='theta_B').loc[['P1', 'P6', 'P7', 'P10'], K.KEL]
U.cek('theta_B P1 (lenggang..jenuh)', [1.0, 4.8, 4.1, 3.0], pk.loc['P1'].round(1).values, toleransi=0.05, sumber='naskah Tabel theta')
U.cek('theta_B P6 (s)', [0.39, 1.34, 2.14, 2.21], pk.loc['P6'].round(2).values, toleransi=0.005, sumber='naskah Tabel theta')
U.cek('theta_B P7 (%)', [4.3, 4.6, 6.6, 6.7], pk.loc['P7'].round(1).values, toleransi=0.05, sumber='naskah Tabel theta')
U.cek('theta_B P10', [1.80, 2.64, 3.67, 3.03], pk.loc['P10'].round(2).values, toleransi=0.005, sumber='naskah Tabel theta')
U.simpan(os.path.join(HASIL, 'uji_reproduksi_tahap3.csv'))
print(f'selesai tahap III dalam {time.time() - t0:.0f} s:', U.tabel().status.value_counts().to_dict())
