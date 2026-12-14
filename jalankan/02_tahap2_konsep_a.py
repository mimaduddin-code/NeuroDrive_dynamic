# -*- coding: utf-8 -*-
"""Tahap II (konsep A): langkah 5-11 dan putaran 1, dengan uji reproduksi terhadap berkas hasil asli (9-11 Des 2026).

Pakai (dari folder paket):  python jalankan/02_tahap2_konsep_a.py
  NDD_HASIL  folder keluaran (bawaan <paket>/hasil);  NDD_DATA  folder data/ dan vissim/ (bawaan folder paket)
  NDD_JOBS   jumlah proses paralel (bawaan semua inti)
Keluaran: hasil/tahap2/*.csv, tabel gabungan 2.200 run (hasil/vissim_2200run_per_lengan.csv.gz), cache surrogate di
hasil/.cache, uji reproduksi hasil/uji_reproduksi_tahap2.csv.
Butuh numpy, pandas, scipy, scikit-learn, joblib. Validasi silang (1.200 pelatihan ensembel) memakan waktu terlama:
sekitar 40-90 menit pada 2-4 inti; hasilnya disimpan di cache sehingga pengulangan hanya beberapa menit.
"""
import os, sys, pickle, time
import numpy as np
import pandas as pd

PAKET = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, PAKET)
from ndd import konfigurasi as K
from ndd.tahap2_konsep_a import desain, vissim_com, hasil_vissim as HV, surrogate as S, sensitivitas as SE, identifiabilitas as ID, kalibrasi_cepat as KC
from ndd.uji import Pencatat

DATA = os.environ.get('NDD_DATA', PAKET); HASIL = os.environ.get('NDD_HASIL', os.path.join(PAKET, 'hasil'))
NJ = int(os.environ.get('NDD_JOBS', '-1'))
D2 = os.path.join(DATA, 'data', 'tahap2'); OUT = os.path.join(HASIL, 'tahap2'); CACHE = os.path.join(HASIL, '.cache')
for d in (OUT, CACHE): os.makedirs(d, exist_ok=True)
asli = lambda sub, f: pd.read_csv(os.path.join(D2, sub, f))
U = Pencatat('II'); t0 = time.time()
TAG = '800titik_20261209'; OUTK = S.kolom_keluaran(K.ARM); MASUKAN = SE.MASUKAN

# ---- langkah 5: desain LHS 800
D = desain.desain_lhs()
D0 = asli('l05_desain_lhs800', 'desain_lhs800_seed20261209.csv')
U.cek('desain LHS800: selisih numerik', 0.0, float(np.abs(D[MASUKAN].values - D0[MASUKAN].values).max()), toleransi=1e-4, sumber='desain_lhs800_seed20261209.csv')
U.cek('desain LHS800: pelanggaran D4', 0, desain.langgar_d4(D), sumber='README kampanye_lhs800'); U.cek('desain LHS800: titik P1 = 1', 80, int((D.P1 == 1).sum()), sumber='README kampanye_lhs800')

# ---- langkah 6-7: runner COM (uji kering) dan pembaca hasil
rek, log = vissim_com.uji_kering(D0.iloc[0].to_dict())
U.cek('uji kering COM: rekaman terbaca sebagai data latih', 1, len(HV.tabel_lebar([rek]).dropna()), sumber='format hasil_lhs800.jsonl')
U.cek('uji kering COM: P7 dikirim sebagai pecahan', D0.P7.iloc[0] * 0.01, [x[3] for x in log if x[0] == 'set' and x[2] == 'SleepProb'][0], sumber='neurodrivez3 config.py')
G = HV.tabel_gabungan(os.path.join(DATA, 'vissim')); G.to_csv(os.path.join(HASIL, 'vissim_2200run_per_lengan.csv.gz'), index=False)
n_run = G.groupby('kampanye').run_id.nunique()
for kp, n in (('II_l06_l07_LHS800_800run', 800), ('II_putaran1_verifikasi_40run', 40), ('III_B2_B300_1200run', 1200), ('IV_l13_putaran2_100run', 100), ('IV_l13_putaran3_60run', 60)):
    U.cek(f'run VISSIM {kp}', n, int(n_run[kp]), sumber='log_kampanye.txt')
U.cek('run VISSIM total', 2200, int(n_run.sum()), sumber='naskah v8')

# ---- langkah 8: data latih
df = HV.tabel_lebar(HV.baca_jsonl(os.path.join(DATA, 'vissim', 'II_l06_l07_LHS800_800run', 'hasil_lhs800.jsonl'))).dropna().reset_index(drop=True)
L0 = asli('l08_l09_surrogate', f'data_latih_dan_kelas_{TAG}.csv')
U.cek('data latih: jumlah titik', 800, len(df), sumber=f'data_latih_dan_kelas_{TAG}.csv')
U.cek('data latih: P, skala, d500, d50, q (12 keluaran)', L0[MASUKAN + OUTK].values, df[MASUKAN + OUTK].values, sumber=f'data_latih_dan_kelas_{TAG}.csv')

# ---- langkah 8-9: validasi silang, kurva belajar, surrogate final (cache)
fc = os.path.join(CACHE, 'tahap2_surrogate800.pkl')
if os.path.exists(fc):
    R, oof, lc, fin = pickle.load(open(fc, 'rb'))
else:
    R, oof = S.validasi_silang(df, MASUKAN, OUTK, n_jobs=NJ); print(f'CV selesai {time.time() - t0:.0f} s', flush=True)
    lc = S.kurva_belajar(df, MASUKAN, OUTK, n_jobs=NJ); fin = S.latih_final(df, MASUKAN, OUTK, n_jobs=NJ)
    pickle.dump((R, oof, lc, fin), open(fc, 'wb'))
per = S.kinerja_per_keluaran(R, OUTK); per.round(4).to_csv(os.path.join(OUT, 'surrogate_kinerja_per_keluaran.csv'), index=False)
ba = S.banding_arsitektur(R); ba.round(3).to_csv(os.path.join(OUT, 'surrogate_banding_arsitektur.csv'))
S.galat_per_pita(df, oof, K.ARM).round(2).to_csv(os.path.join(OUT, 'surrogate_galat_per_pita.csv'), index=False)
lcs = lc.groupby(['jenis', 'n_latih'])[['R2', 'MAPE']].mean().reset_index(); lcs.round(3).to_csv(os.path.join(OUT, 'surrogate_kurva_belajar.csv'), index=False)
P0 = asli('l08_l09_surrogate', f'surrogate_kinerja_per_keluaran_{TAG}.csv')
U.cek('R2 CV 14-8-1 per keluaran (12)', P0.R2.values, per.R2.round(4).values, toleransi=0.005, sumber=f'surrogate_kinerja_per_keluaran_{TAG}.csv')
U.cek('MAPE CV 14-8-1 per keluaran (12)', P0.MAPE.values, per.MAPE.round(4).values, toleransi=0.3, satuan='%', sumber=f'surrogate_kinerja_per_keluaran_{TAG}.csv')
U.cek('RMSE_log CV per keluaran (12)', P0.RMSE_log.values, per.RMSE_log.round(4).values, toleransi=0.005, sumber=f'surrogate_kinerja_per_keluaran_{TAG}.csv')
B0 = pd.read_csv(os.path.join(D2, 'l08_l09_surrogate', f'surrogate_banding_arsitektur_{TAG}.csv'), header=[0, 1], index_col=0)
for j in ('d500', 'q', 'd50'):
    U.cek(f'R2 CV banding arsitektur {j} (14-16-1, 14-16-8-1, 14-8-1)', B0[('R2', j)].values, ba[('R2', j)].reindex(B0.index).round(3).values, toleransi=0.005, sumber=f'surrogate_banding_arsitektur_{TAG}.csv; naskah Surrogate Performance')
LC0 = asli('l08_l09_surrogate', f'surrogate_kurva_belajar_{TAG}.csv')
U.cek('kurva belajar MAPE (jenis x n_latih)', LC0.MAPE.values, lcs.MAPE.round(3).values, toleransi=0.3 * 3, satuan='%', sumber=f'surrogate_kurva_belajar_{TAG}.csv (toleransi 3x: 3 pembagian)')
U.cek('jumlah bobot 14-8-1 / 14-16-8-1', [129, 385], [S.jumlah_bobot((8,)), S.jumlah_bobot((16, 8))], sumber='naskah Surrogate Performance')

# ---- langkah 11: identifiabilitas d* (Laplace)
lp = ID.Laplace(fin, OUTK, per.set_index('keluaran').RMSE_log.reindex(OUTK).values).tabel(); lp.round(3).to_csv(os.path.join(OUT, 'identifiabilitas_dstar_laplace.csv'), index=False)
LP0 = asli('l11_identifiabilitas', f'identifiabilitas_dstar_laplace_{TAG}.csv')
U.cek('rasio deteksi d* (16 varian)', LP0.rasio_deteksi.values, lp.rasio_deteksi.round(3).values, toleransi=0.05, sumber=f'identifiabilitas_dstar_laplace_{TAG}.csv; naskah Gambar 8')

# ---- langkah 10: kelas LHS, Sobol, PRCC, Olden, uji silang
df = SE.kelas_lhs(df, fin); df.to_csv(os.path.join(OUT, 'data_latih_dan_kelas.csv'), index=False)
beda = sum(int((df[f'kelas_{a}'].values != L0[f'kelas_{a}'].values).sum()) for a in K.ARM)
U.cek('kelas titik-lengan LHS (surrogate, theta tengah): label berbeda', 0, beda, toleransi=10, sumber=f'data_latih_dan_kelas_{TAG}.csv')
nk = pd.concat([df[f'kelas_{a}'] for a in K.ARM]).value_counts().reindex(K.KEL)
U.cek('titik-lengan per kelas (lenggang, normal, padat, jenuh)', [478, 1204, 155, 1363], nk.values, toleransi=10, sumber='naskah Tabel kelas')
goo = pd.read_csv(os.path.join(DATA, 'data', 'tahap1', 'l02_l03_proksi_kelas_target', 'target_per_lengan_kelas_siang_bobotwaktu_20261209_v3.csv'))
SE.cakupan_target_google(df, goo).round(1).to_csv(os.path.join(OUT, 'cakupan_data_latih_vs_target_google.csv'), index=False)
rs = np.random.default_rng(20261210)
fs = os.path.join(CACHE, 'tahap2_sobol.pkl')
if os.path.exists(fs):
    sg, bk = pickle.load(open(fs, 'rb'))
else:
    sg = SE.sobol_global(fin, OUTK, rs); bk = SE.sobol_bersyarat_kelas(df, fin, rs); pickle.dump((sg, bk), open(fs, 'wb'))
sg.round(4).to_csv(os.path.join(OUT, 'sobol_global.csv'), index=False)
for k, t in bk.items():
    t.round(4).to_csv(os.path.join(OUT, f'{k}.csv'), index=False)
SG0 = asli('l10_sensitivitas', f'sobol_global_{TAG}.csv')
U.cek('Sobol global ST (12 keluaran x 14 masukan)', SG0.ST.values, sg.ST.round(4).values, toleransi=0.02, sumber=f'sobol_global_{TAG}.csv')
own = lambda t, j: np.mean([t[(t.keluaran == f'{j}_{a}') & (t.masukan == f'volume_scale_{i + 1}')].ST.iloc[0] for i, a in enumerate(K.ARM)])
U.cek('ST permintaan lengan sendiri, tundaan lengan dan antrean', [0.96, 0.98], [round(own(sg, 'd500'), 2), round(own(sg, 'q'), 2)], toleransi=0.01, sumber='naskah Parameter Influence (0,96 dan 0,98)')
SK0 = asli('l10_sensitivitas', f'sobol_bersyarat_kelas_{TAG}.csv')
m_ = SK0.merge(bk['sobol_kelas'], on=['lengan', 'kelas', 'keluaran', 'parameter'], suffixes=('_a', '_b'))
U.cek('Sobol bersyarat kelas ST (sel bersama)', m_.ST_a.values, m_.ST_b.round(4).values, toleransi=0.03, sumber=f'sobol_bersyarat_kelas_{TAG}.csv')
st = bk['sobol_kelas'].query("keluaran == 'd500'").groupby(['kelas', 'parameter']).ST.mean().unstack()
U.cek('ST tundaan lengan: P1 lenggang; P6, P7, P10 padat dan jenuh (%)', [81, 29, 45, 17, 27, 40, 28],
      (st.loc[['lenggang', 'padat', 'jenuh', 'padat', 'jenuh', 'padat', 'jenuh'], ['P1', 'P6', 'P6', 'P7', 'P7', 'P10', 'P10']].values.diagonal() * 100).round(0),
      toleransi=3, satuan='%', sumber='naskah Parameter Influence')
me = bk['pengaruh_utama']; e10 = me[me.parameter == 'P10'].groupby('kelas').efek_d500.mean().reindex(K.KEL)
U.cek('efek P10 kuartil atas-bawah pada tundaan lengan (s)', [0.9, 19.4, 152.0, 74.5], e10.round(1).values, toleransi=5, satuan='s', sumber='naskah Tabel silang')
el = bk['elastisitas_dstar'].query("keluaran == 'd500' and kelas == 'padat'")
U.cek('R2 d* pada ln tundaan lengan, kelas padat (min, maks)', [0.42, 0.52], [round(el.R2_dstar.min(), 2), round(el.R2_dstar.max(), 2)], toleransi=0.03, sumber='naskah Tabel kelas')
pr = SE.prcc_vissim_per_kelas(df); pr.round(4).to_csv(os.path.join(OUT, 'prcc_vissim_per_kelas.csv'), index=False)
PR0 = asli('l10_sensitivitas', f'prcc_vissim_per_kelas_{TAG}.csv'); m_ = PR0.merge(pr, on=['kelas', 'keluaran', 'masukan'], suffixes=('_a', '_b'))
U.cek('PRCC VISSIM per kelas (semua sel)', m_.PRCC_a.values, m_.PRCC_b.round(4).values, toleransi=0.02, sumber=f'prcc_vissim_per_kelas_{TAG}.csv')
pp = pr[(pr.kelas == 'padat') & (pr.keluaran == 'd500')].set_index('masukan')
U.cek('PRCC padat tundaan lengan P1, P6, P7, P8, P9, P10', [0.57, 0.78, 0.69, 0.46, 0.57, 0.77], pp.PRCC.reindex(['P1', 'P6', 'P7', 'P8', 'P9', 'P10']).round(2).values,
      toleransi=0.02, sumber='naskah Cross-check (155 titik-lengan)')
ol = SE.olden(fin, OUTK); ol.round(4).to_csv(os.path.join(OUT, 'bobot_olden.csv'), index=False)
OL0 = asli('l10_sensitivitas', f'bobot_olden_{TAG}.csv')
U.cek('Olden relatif (%)', OL0.relatif_pct.values, ol.relatif_pct.round(4).values, toleransi=3, satuan='%', sumber=f'bobot_olden_{TAG}.csv')
SE.peran_neuron(fin['d500_Barat'], df[MASUKAN].values.astype(float)).round(3).to_csv(os.path.join(OUT, 'peran_neuron_d500_Barat_anggota1.csv'), index=False)
us, rk = SE.uji_silang(me, bk['sobol_kelas'], pr); us.round(4).to_csv(os.path.join(OUT, 'uji_silang_surrogate_vissim.csv'), index=False); rk.round(3).to_csv(os.path.join(OUT, 'uji_silang_ringkas.csv'), index=False)
US0 = asli('l10_sensitivitas', f'uji_silang_surrogate_vissim_{TAG}.csv'); ny0 = US0.p_vissim < 0.05
U.cek('uji silang asli: efek nyata dan arah sama', [75, 70], [int(ny0.sum()), int((np.sign(US0.efek_surrogate) == np.sign(US0.PRCC_vissim))[ny0].sum())], sumber=f'uji_silang_surrogate_vissim_{TAG}.csv; naskah 70 dari 75')
U.cek('uji silang tulis ulang: efek nyata dan arah sama', [75, 70], [int(rk.n_nyata.sum()), int(rk.n_arah_sama.sum())], toleransi=2, sumber='naskah 70 dari 75')
from scipy import stats      # naskah menghitung Spearman dari tabel uji silang yang dibulatkan 4 desimal (peringkat seri berubah)
r_ = us.round(4).groupby(['keluaran', 'kelas']).apply(lambda g: stats.spearmanr(g.ST_surrogate, g.PRCC_vissim.abs()).correlation)
U.cek('Spearman |PRCC| lawan ST, 3 keluaran x 4 kelas (min, maks), tabel dibulatkan', [0.71, 0.97], [round(r_.min(), 2), round(r_.max(), 2)], toleransi=0.005, sumber='naskah v8 Cross-check')
U.cek('Spearman |PRCC| lawan ST, 3 keluaran x 4 kelas (min, maks), nilai penuh', [0.72, 0.98], [round(rk.spearman_absPRCC_ST.min(), 2), round(rk.spearman_absPRCC_ST.max(), 2)], toleransi=0.005, sumber='naskah v9 Cross-check')

# ---- putaran 1: verifikasi VISSIM 40 run dan fungsi biaya kalibrasi cepat
kd = asli('putaran1_kalibrasi_cepat', 'kandidat_prediksi_surrogate_800titik_20261210.csv')
Gv = G[G.kampanye == 'II_putaran1_verifikasi_40run']
rv = KC.ringkas_verifikasi(Gv, kd); rv.to_csv(os.path.join(OUT, 'verifikasi_ringkas_per_skenario.csv'), index=False)
RV0 = asli('putaran1_kalibrasi_cepat', 'verifikasi_ringkas_per_skenario_20261211.csv'); m_ = RV0.merge(rv, on=['model', 'kelas', 'keluaran', 'lengan'], suffixes=('_a', '_b'))
U.cek('verifikasi 40 run: rerata lima benih (96 sel)', m_.vissim_a.values, m_.vissim_b.values, sumber='verifikasi_ringkas_per_skenario_20261211.csv')
U.cek('verifikasi 40 run: galat surrogate (96 sel)', m_.galat_surr_a.values, m_.galat_surr_b.values, toleransi=1e-9, sumber='verifikasi_ringkas_per_skenario_20261211.csv')
g, cv = KC.tabel_verifikasi(rv); g.round(1).to_csv(os.path.join(OUT, 'tabel_verifikasi_putaran1.csv'))
U.cek('Tabel verifikasi M0: d500, q, d50 (min-maks, %)', [5.2, 11.9, 7.9, 17.4, 3.3, 6.4], g.loc['M0'].reindex(['d500', 'q', 'd50']).round(1).values.ravel(), toleransi=0.05, satuan='%', sumber='naskah Tabel verifikasi')
U.cek('Tabel verifikasi M1: d500, q, d50 (min-maks, %)', [4.7, 27.4, 10.4, 27.7, 5.1, 17.9], g.loc['M1'].reindex(['d500', 'q', 'd50']).round(1).values.ravel(), toleransi=0.05, satuan='%', sumber='naskah Tabel verifikasi')
U.cek('CV benih median d500, q, d50 (%)', [10.0, 9.9, 4.5], cv.reindex(['d500', 'q', 'd50']).round(1).values, toleransi=0.05, satuan='%', sumber='naskah Tabel verifikasi')
pw = bk['permintaan_wakil']; smed = {}
for i, a in enumerate(K.ARM):
    for k in K.KEL:
        sel = df[f'kelas_{a}'] == k
        smed[(a, k)] = float(df.loc[sel, f'volume_scale_{i + 1}'].median()) if sel.sum() >= 5 else float(df[f'volume_scale_{i + 1}'].median())
bc = KC.BiayaPutaran1(fin, goo, per.set_index('keluaran').RMSE_log.to_dict(), smed)
for mdl, J0 in (('M0', 167.76), ('M1', 118.23)):
    r = kd[kd.model == mdl].set_index('kelas')
    J, jd, jp = bc.J({k: r.loc[k, K.PAR].values.astype(float) for k in K.KEL}, {k: r.loc[k, SE.SKALA].values.astype(float) for k in K.KEL},
                     r.iloc[0][[f'eta_{a}' for a in K.ARM]].values.astype(float), rinci=True)
    if mdl == 'M0':
        U.cek('putaran 1: J bagian data pada kandidat M0 (fungsi biaya disusun ulang)', 143.1, round(jd, 1), toleransi=1.0, sumber='ringkasan_kalibrasi_cepat_800titik_20261210.csv (J_data)')
    U.cek(f'putaran 1: J total pada kandidat {mdl} (bagian prior permintaan tidak dapat disusun ulang)', J0, round(J, 2), toleransi=0.0,
          sumber='kandidat_prediksi_surrogate_800titik_20261210.csv')
    print(f'   {mdl}: J {J:.2f} = data {jd:.2f} + prior permintaan {jp:.2f}')
if os.environ.get('NDD_DE', '0') == '1':      # evolusi diferensial (beberapa menit per benih); bawaan dilewati
    de = KC.evolusi_diferensial(bc, 'M0', seed=100); print('DE M0 benih 100: J', round(de['J'], 2), 'theta', np.round(de['theta']['normal'], 3))
    U.cek('putaran 1: J minimum DE M0 (benih 100)', 167.76, round(de['J'], 2), toleransi=0.05 * 167.76, sumber='ringkasan_kalibrasi_cepat_800titik_20261210.csv')

U.simpan(os.path.join(HASIL, 'uji_reproduksi_tahap2.csv'))
st_ = U.tabel().status.value_counts().to_dict(); print(f'selesai tahap II dalam {time.time() - t0:.0f} s:', st_)
