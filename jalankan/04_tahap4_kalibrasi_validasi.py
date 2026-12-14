# -*- coding: utf-8 -*-
"""Tahap IV (langkah 12-15): surrogate 2.140 run, kalibrasi Bayes M0/L/M2, theta wakil, H0b, triangulasi, validasi 20 set.

Pakai (dari folder paket):  python jalankan/04_tahap4_kalibrasi_validasi.py   (NDD_DATA, NDD_HASIL seperti tahap II)
  NDD_NUTS=1   jalankan ulang NUTS putaran 3 (M2, M0 sembilan strata + bridge sampling, L; sekitar 1-3 jam, butuh jax dan numpyro)
               lalu bandingkan dengan posterior tersimpan; bawaan: posterior tersimpan (data/tahap4/l12_kalibrasi_bayes/*.npz).
  NDD_SURR=1   latih ulang surrogate 2.140 run dan validasi silangnya (sekitar 10-20 menit); bawaan: bobot tersimpan.
Keluaran: hasil/tahap4/*.csv; uji reproduksi hasil/uji_reproduksi_tahap4.csv.
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, PAKET)
from ndd import konfigurasi as K
from ndd.tahap1_data import pemantauan, target as TGT, sintetis
from ndd.tahap4_kalibrasi import surrogate2140 as S4, posterior as PO, validasi as VA, h0b as HB
from ndd.uji import Pencatat

DATA = os.environ.get('NDD_DATA', PAKET); HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))
D4 = os.path.join(DATA, 'data', 'tahap4'); D1 = os.path.join(DATA, 'data', 'tahap1'); VIS = os.path.join(DATA, 'vissim')
OUT = os.path.join(HASIL, 'tahap4'); CACHE = os.path.join(HASIL, '.cache')
for d in (OUT, CACHE): os.makedirs(d, exist_ok=True)
U = Pencatat('IV'); t0 = time.time(); BAY = os.path.join(D4, 'l12_kalibrasi_bayes')

# ---- langkah 12a: surrogate 2.140 run
X, Y, ids = S4.matriks(VIS); U.cek('surrogate 2140: jumlah run latih', 2140, len(ids), sumber='naskah v8 (2.140 run)')
P = S4.muat_npz(os.path.join(BAY, 'surrogate2140_bobot_20261214.npz')); CV0 = pd.read_csv(os.path.join(BAY, 'surrogate2140_cv_20261213.csv'))
if os.environ.get('NDD_SURR', '0') == '1':
    fc = os.path.join(CACHE, 'surrogate2140_ulang.pkl')
    P1_, CV = pickle.load(open(fc, 'rb')) if os.path.exists(fc) else (S4.latih_surr(X, Y), S4.validasi_silang(X, Y))
    pickle.dump((P1_, CV), open(fc, 'wb')); CV.to_csv(os.path.join(OUT, 'surrogate2140_cv.csv'), index=False)
    U.cek('surrogate 2140: bobot W1 latih ulang (12 keluaran)', np.stack([P[o]['W1'] for o in S4.OUTS]), np.stack([P1_[o]['W1'] for o in S4.OUTS]),
          toleransi=1e-6, sumber='surrogate2140_bobot_20261214.npz')
    U.cek('surrogate 2140: R2, MAPE, RMSE_log CV (12 keluaran)', CV0[['R2', 'MAPE', 'RMSE_log']].values, CV[['R2', 'MAPE', 'RMSE_log']].values,
          toleransi=0.005, sumber='surrogate2140_cv_20261213.csv')
    P = P1_      # bobot float64 hasil latih ulang (npz menyimpan float32); NUTS ulang dengan P ini mengikuti jalur aslinya
else:
    CV = CV0
rg = lambda j, kol: [round(CV[CV.keluaran.str.startswith(j)][kol].min(), 3), round(CV[CV.keluaran.str.startswith(j)][kol].max(), 3)]
U.cek('R2 CV 2140: d500, q, d50 (min, maks)', [0.945, 0.983, 0.962, 0.989, 0.885, 0.925], rg('d500_', 'R2') + rg('q_', 'R2') + rg('d50_', 'R2'),
      toleransi=0.0015, sumber='naskah Surrogate Performance')
sd_d, sd_q = S4.sd_kemungkinan(CV0)     # dari berkas CV asli: CV latih ulang berbeda 1e-16, cukup untuk memisahkan lintasan NUTS

# target v3 (berkas, dibulatkan seperti p3lib.target_v3) dan jangkar J21
TG = pd.read_csv(os.path.join(D1, 'l02_l03_proksi_kelas_target', 'target_per_lengan_kelas_siang_bobotwaktu_20261209_v3.csv')).set_index(['lengan', 'kelas'])
Td = np.array([[TG.loc[(a, k), 'tundaan_med'] for a in K.ARM] for k in K.KEL]); Tq = np.array([[TG.loc[(a, k), 'antrean_med'] for a in K.ARM] for k in K.KEL])
xk = np.array([np.mean([np.log(TG.loc[(a, k), 'delta_med']) for a in K.ARM]) for k in K.KEL])
AK = pd.read_csv(os.path.join(DATA, 'data', 'tahap2', 'jangkar_dan_arah', 'ketersediaan_jangkar_3target_siang0621_20261211.csv')).set_index(['kelas', 'lengan'])
J21 = np.array([[AK.loc[(k, a), 'skala'] for a in K.ARM] for k in K.KEL])

# ---- langkah 12b: posterior NUTS (tersimpan, atau dijalankan ulang)
STR0 = PO.muat_npz(os.path.join(BAY, 'posterior_putaran3_M0_strata_20261214.npz'))
L0 = PO.muat_npz(os.path.join(BAY, 'posterior_putaran3_L_20261214.npz')); M20 = PO.muat_npz(os.path.join(BAY, 'posterior_putaran3_M2_20261214.npz'))
if os.environ.get('NDD_NUTS', '0') == '1':
    import numpyro; numpyro.set_host_device_count(4)
    import jax; jax.config.update('jax_enable_x64', True)
    from ndd.tahap4_kalibrasi import bayes as BY
    BY.siapkan(P, Td, Tq, xk, J21, sd_d, sd_q); fn = os.path.join(CACHE, 'nuts_putaran3_ulang.pkl')
    if os.path.exists(fn):
        STR, L, M2 = pickle.load(open(fn, 'rb'))
    else:
        sm, dg = BY.jalankan_nuts(BY.model_disk, 'M2', 2000, 3000, 20261215, BY.SITUS['M2']); M2 = dict(s=sm, **dg); print('M2', dg, flush=True)
        STR = BY.m0_strata(); print('M0 strata selesai', flush=True)
        sm, dg = BY.jalankan_nuts(BY.model_disk, 'L', 3000, 6000, 20261216, BY.SITUS['L']); L = dict(s=sm, **dg); print('L', dg, flush=True)
        pickle.dump((STR, L, M2), open(fn, 'wb'))
    for nm, a, b in (('M2', M20['s'], M2['s']), ('L', L0['s'], L['s']), ('M0 strata 6', STR0[6]['s'], STR[6]['s'])):
        for site in ('ln_eta', 'gamma', 'lns'):
            ma, mb = np.median(a[site].reshape(-1, *a[site].shape[2:]), 0), np.median(b[site].reshape(-1, *b[site].shape[2:]), 0)
            mc = np.std(a[site].reshape(-1, *a[site].shape[2:]), 0) / np.sqrt(np.maximum(a[site].shape[0] * a[site].shape[1] / 10, 1))   # galat MC kasar (ESS ~ n/10)
            U.cek(f'NUTS ulang {nm}: median {site} (dalam 1 galat MC)', 0.0, float(np.max(np.abs(ma - mb) / mc)), toleransi=1.0, sumber='posterior_putaran3 npz')
    U.cek('NUTS ulang: P(P1 = j) M0 (9 strata)', PO.peluang_P1_M0(STR0), PO.peluang_P1_M0(STR), toleransi=0.03, sumber='posterior_putaran3_M0_strata npz')
    ASLI = os.environ.get('NDD_NUTS_ASLI')     # opsional: folder pickle float64 asli (M2.pkl, L.pkl, M0_strata.pkl) untuk uji identik sampel
    if ASLI:
        A = {n: pickle.load(open(os.path.join(ASLI, n + '.pkl'), 'rb')) for n in ('M2', 'L', 'M0_strata')}
        for nm, a, b in (('M2', A['M2']['s'], M2['s']), ('L', A['L']['s'], L['s'])):
            U.cek(f'NUTS ulang {nm}: seluruh sampel identik dengan pickle asli', 0.0,
                  max(float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k])))) for k in a), toleransi=0.0, sumber=f'{nm}.pkl (float64)')
        U.cek('NUTS ulang M0: logZ sembilan strata identik dengan pickle asli', [A['M0_strata'][j]['logZ'] for j in sorted(STR)],
              [STR[j]['logZ'] for j in sorted(STR)], toleransi=0.0, sumber='M0_strata.pkl (float64)')
else:
    STR, L, M2 = STR0, L0, M20
PJ = PO.peluang_P1_M0(STR)
U.cek('P(P1 = 6 | y) M0', 0.31, round(float(PJ[4]), 2), toleransi=0.005, sumber='naskah Bayesian Calibration')
dg = pd.DataFrame([dict(model=f'M0_P1={j}', rhat=STR[j]['rhat'], ess=STR[j]['ess'], div=STR[j]['div']) for j in sorted(STR)]
                  + [dict(model=m, rhat=s['rhat'], ess=s['ess'], div=s['div']) for m, s in (('L', L), ('M2', M2))])
dg.to_csv(os.path.join(OUT, 'nuts_putaran3_diagnostik.csv'), index=False)
d0 = dg[dg.model.str.startswith('M0')]
U.cek('NUTS M0 sembilan strata: R-hat maks, ESS min, divergensi', [1.003, 892, 0], [round(d0.rhat.max(), 3), int(d0.ess.min()), int(d0['div'].sum())], toleransi=0.5,
      sumber='naskah (semua strata: R-hat <= 1,003; tanpa divergensi; ESS >= 892)')
U.cek('NUTS L dan M2: divergensi (tidak dilaporkan di naskah v8)', [53, 0], [int(L['div']), int(M2['div'])], sumber='posterior_putaran3 npz')
s6 = STR[6]['s']; p6 = (s6['u'][..., 0] + 1) / 2 * 3; p7 = (s6['u'][..., 1] + 1) / 2 * 10
U.cek('M0 strata 6: P6 median dan CrI 90 % (s); naskah menulis 2,65, nilai 2,6446', [2.06, 1.72, 2.65], np.round(np.percentile(p6, [50, 5, 95]), 2), toleransi=0.005, sumber='naskah Tabel theta')
U.cek('M0 strata 6: P7 median dan CrI 90 % (%)', [8.78, 5.25, 9.88], np.round(np.percentile(p7, [50, 5, 95]), 2), toleransi=0.005, sumber='naskah (8,78; 5,25-9,88)')
TH = PO.theta_wakil(STR, L['s'], M2['s']); TH0 = PO.muat_npz(os.path.join(BAY, 'theta_putaran3_20261214.npz'))['TH']
for m in ('M0', 'L', 'M2'):
    U.cek(f'theta wakil {m}: P1, P6, P7 per kelas', np.r_[TH0[m]['P1'], TH0[m]['P6'], TH0[m]['P7']], np.r_[TH[m]['P1'], TH[m]['P6'], TH[m]['P7']],
          toleransi=1e-4, sumber='theta_putaran3_20261214.npz (npz float32)')
pd.DataFrame([dict(model=m, kelas=k, P1=TH[m]['P1'][i], P6=TH[m]['P6'][i], P7=TH[m]['P7'][i], **{f'skala_{a}': TH[m]['S'][i, j] for j, a in enumerate(K.ARM)})
              for m in TH for i, k in enumerate(K.KEL)]).to_csv(os.path.join(OUT, 'theta_wakil_putaran3.csv'), index=False)

# ---- langkah 15: H0b (WAIC, kontras)
SMP, _ = HB.sampel_posterior(STR, L['s'], M2['s'])
ga = np.median(SMP['M0']['ga'], 0)     # campuran strata menurut P(P1 = j | y)
U.cek('gamma median M0 campuran strata (min, maks)', [1.24, 1.36], [round(ga.min(), 2), round(ga.max(), 2)], toleransi=0.005, sumber='naskah (1,24-1,36)')
WT, KT = HB.waic_dan_kontras(SMP, P, sd_d, sd_q, np.log1p(Td), np.log1p(Tq)); WT.to_csv(os.path.join(OUT, 'H0b_banding_model_WAIC.csv')); KT.to_csv(os.path.join(OUT, 'H0b_kontras_acuan_normal.csv'), index=False)
WT0 = pd.read_csv(os.path.join(D4, 'l15_uji_H0b', 'H0b_banding_model_WAIC_putaran3_20261214.csv'), index_col=0)
U.cek('WAIC, dWAIC, se (M0, L, M2)', WT0[['WAIC', 'dWAIC', 'se_dWAIC']].values, WT.reindex(WT0.index)[['WAIC', 'dWAIC', 'se_dWAIC']].values.astype(float),
      toleransi=1e-4, sumber='H0b_banding_model_WAIC_putaran3_20261214.csv (posterior npz float32)')
U.cek('dWAIC M0 dan M2 terhadap L (+- se)', [5.2, 4.8, 1.9, 2.6], np.round([WT.loc['M0', 'dWAIC'], WT.loc['M0', 'se_dWAIC'], WT.loc['M2', 'dWAIC'], WT.loc['M2', 'se_dWAIC']], 1),
      toleransi=0.05, sumber='naskah H0b (5,2 +- 4,8; 1,9 +- 2,6)')
KT0 = pd.read_csv(os.path.join(D4, 'l15_uji_H0b', 'H0b_kontras_acuan_normal_putaran3_20261214.csv'))
U.cek('kontras kelas - normal (p05, median, p95, P_positif)', KT0[['p05', 'median', 'p95', 'P_positif']].values, KT[['p05', 'median', 'p95', 'P_positif']].values,
      toleransi=1e-4, sumber='H0b_kontras_acuan_normal_putaran3_20261214.csv (posterior npz float32)')

# ---- triangulasi konsep A (L, M2) dan konsep B (theta_B)
TBk = pd.read_csv(os.path.join(DATA, 'data', 'tahap3', 'B5_pembaca_akhir', 'B5_akhir_thetaB_per_kelas_20261213.csv'))
TR = HB.triangulasi(TBk, L['s'], M2['s']); TR.to_csv(os.path.join(OUT, 'triangulasi_thetaA_thetaB_per_kelas.csv'), index=False)
TR0 = pd.read_csv(os.path.join(D4, 'triangulasi', 'triangulasi_thetaA_thetaB_per_kelas_20261214.csv'))
U.cek('triangulasi: z L dan z M2 (16 pasangan)', TR0[['z_L', 'z_M2']].values, TR[['z_L', 'z_M2']].values, toleransi=1e-4, sumber='triangulasi_thetaA_thetaB_per_kelas_20261214.csv (posterior npz float32)')
U.cek('triangulasi: pasangan konsisten dengan L dan M2', 15, int((TR.konsisten_L & TR.konsisten_M2).sum()), sumber='naskah (15 dari 16)')
U.cek('triangulasi: z P10 kelas padat', 2.11, round(float(TR[(TR.kelas == 'padat') & (TR.parameter == 'P10')].z_L.iloc[0]), 2), toleransi=0.005, sumber='naskah (z = 2,11)')

# ---- langkah 13-14: validasi parameter terbaik tahap II-IV pada 20 set sintetis
PR = pd.read_csv(os.path.join(D1, 'l02_l03_proksi_kelas_target', 'proksi_per_rekaman_20261209_v2.csv'), parse_dates=['waktu'])
TT = TGT.target_per_kelas(PR, bulat=False).set_index(['lengan', 'kelas'])
TB = {c: dict(tundaan=TT.loc[c, 'tundaan_med'], antrean=TT.loc[c, 'antrean_med'], volume=TG.loc[c, 'vol_inv_med']) for c in VA.EV + VA.LG}
Z = np.load(os.path.join(D1, 'l04_set_sintetis', 'sintesis20_rekaman_20261214.npz'), allow_pickle=True)
TS = sintetis.target_replikasi(Z, PR[['lengan', 'waktu']], sel=VA.EV + VA.LG)
opIV = (np.median(STR[6]['s']['ln_eta'].reshape(-1, 4), 0), np.median(STR[6]['s']['gamma'].reshape(-1, 4), 0))
OPR = {'II': VA.OPERATOR_II, 'III': VA.OPERATOR_III, 'IV': opIV}; V = {}
for th, (kp, f, mdl) in VA.SUMBER_RUN.items():
    R = VA.baca_runs(os.path.join(VIS, kp, f), kunci='model'); V[th] = VA.rerata_vissim(R[R.grup == mdl], OPR[th])
RS, SL = VA.validasi_tahap(V, TS, TB); RS.to_csv(os.path.join(OUT, 'langkah14_validasi_set_sintetis_tahapII_III_IV.csv'), index=False)
SL.to_csv(os.path.join(OUT, 'langkah14_validasi_per_sel_tahapII_III_IV.csv'), index=False)
RS0 = pd.read_csv(os.path.join(D4, 'l14_validasi', 'langkah14_validasi_set_sintetis_tahapII_III_IV_20261214.csv'))
kol = ['MAPE_med', 'R2_med', 'U_med', 'pita_gabungan_MAPE_p95', 'pita_gabungan_R2_p05', 'pita_gabungan_U_p95']
a_, b_ = RS0[RS0.MAPE_med.notna()], RS[RS.MAPE_med.notna()]
U.cek('validasi 20 set: MAPE, R2, U median dan pita (9 baris)', a_[kol].values, b_[kol].values, toleransi=1e-4, sumber='langkah14_validasi_set_sintetis_tahapII_III_IV_20261214.csv (posterior npz float32)')
U.cek('validasi 20 set: lolos langkah 14 (9 baris)', ' '.join(a_.lolos_langkah14), ' '.join(b_.lolos_langkah14), sumber='langkah14_validasi_set_sintetis_tahapII_III_IV_20261214.csv')
td = RS[(RS.besaran == 'tundaan') & RS.MAPE_med.notna()].set_index('tahap')
for th, harap in (('II', [11.5, 0.75, 0.112]), ('III', [28.4, 0.36, 0.152]), ('IV', [6.8, 0.953, 0.046])):
    U.cek(f'validasi tundaan tahap {th}: MAPE, R2, U median', harap, [round(td.loc[th, 'MAPE_med'], 1), round(td.loc[th, 'R2_med'], 3 if th == 'IV' else 2), round(td.loc[th, 'U_med'], 3)],
          toleransi=0.0005, sumber='naskah Validation (Tabel validasi)')
U.cek('validasi tundaan tahap IV: lolos', '20/20', td.loc['IV', 'lolos_langkah14'], sumber='naskah (20 dari 20)')
OPm = {m: (np.median(SMP[m]['le'], 0), np.median(SMP[m]['ga'], 0)) for m in ('M0', 'L', 'M2')}
VR = VA.vissim_satu_vs_per_kelas(VA.baca_runs(os.path.join(VIS, 'IV_l13_putaran3_60run', 'hasil_profilB.jsonl'), kunci='model'), OPm, TS)
VR.to_csv(os.path.join(OUT, 'H0b_vissim_satu_vs_per_kelas.csv'), index=False)
VR0 = pd.read_csv(os.path.join(D4, 'l15_uji_H0b', 'H0b_vissim_satu_vs_per_kelas_putaran3_20261214.csv'))
U.cek('H0b VISSIM: MAPE, R2, U median (M0, L, M2 x tundaan, antrean)', VR0[['MAPE_med', 'R2_med', 'U_med']].values, VR[['MAPE_med', 'R2_med', 'U_med']].values,
      toleransi=1e-4, sumber='H0b_vissim_satu_vs_per_kelas_putaran3_20261214.csv (posterior npz float32)')
U.simpan(os.path.join(HASIL, 'uji_reproduksi_tahap4.csv'))
print(f'selesai tahap IV dalam {time.time() - t0:.0f} s:', U.tabel().status.value_counts().to_dict())
