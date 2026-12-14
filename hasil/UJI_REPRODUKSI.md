# Uji reproduksi paket NeuroDrive Dinamis

132 cek dari 5 berkas.

| Tahap | sama | dalam toleransi | berbeda |
| --- | --- | --- | --- |
| I | 14 | 1 | 0 |
| II | 45 | 4 | 6 |
| III | 23 | 0 | 0 |
| IV | 25 | 13 | 1 |

## Cek yang tidak identik

| Tahap | Besaran | Asli | Tulis ulang | Selisih | Toleransi | Status | Sumber |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I | target per lengan x kelas (Tabel 3) | larik (16, 14), rerata 511.912 | larik (16, 14), rerata 511.912 | 0.001 | 0.0011 | dalam toleransi | target ..._v3.csv (pembulatan 3 desimal) |
| II | putaran 1: J bagian data pada kandidat M0 (fungsi biaya disusun ulang) | 143.1 | 143.7 | 0.6 | 1 | dalam toleransi | ringkasan_kalibrasi_cepat_800titik_20261210.csv (J_data) |
| II | putaran 1: J total pada kandidat M0 (bagian prior permintaan tidak dapat disusun ulang) | 167.76 | 160.13 | 7.63 | 0 | berbeda | kandidat_prediksi_surrogate_800titik_20261210.csv |
| II | putaran 1: J total pada kandidat M1 (bagian prior permintaan tidak dapat disusun ulang) | 118.23 | 97.71 | 20.5 | 0 | berbeda | kandidat_prediksi_surrogate_800titik_20261210.csv |
| II | volume jangkar normal-jenuh (12 sel): selisih relatif maks (%) | 0 | 0.63588 | 0.636 | 1 | dalam toleransi | ketersediaan_jangkar_3target_siang0621_20261211.csv; surrogate 840 akun Team tidak tersimpan |
| II | volume jangkar lenggang (4 sel): selisih relatif maks (%) | 0 | 41.3921 | 41.4 | 1 | berbeda | ketersediaan_jangkar_3target_siang0621_20261211.csv; permukaan biaya lenggang datar |
| II | rentang volume jangkar lenggang-jenuh per lengan | larik (8,), rerata 2373.88 | larik (8,), rerata 2462.5 | 477 | 120 | berbeda | naskah Demand Anchor |
| II | target tundaan di dalam pita theta (16 sel) | larik (16,), rerata 0.8125 | larik (16,), rerata 0.75 | 1 | 0 | berbeda | ketersediaan_jangkar_3target_siang0621_20261211.csv |
| II | \|z\| maksimum kemiringan theta terhadap ln delta (normal-jenuh) | 0.34 | 0.31 | 0.03 | 0.3 | dalam toleransi | naskah Demand Anchor (\|z\| <= 0,34) |
| II | sd ln delta akibat theta (lenggang, normal, padat, jenuh) | larik (4,), rerata 0.34125 | larik (4,), rerata 0.345 | 0.017 | 0.05 | dalam toleransi | kondisi_dari_perilaku_sobol_jangkar_siang0621_20261211.csv; naskah 0,07 dan 0,37-0,50 |
| II | ST ln delta per kelas x parameter (40) | larik (40,), rerata 0.113466 | larik (40,), rerata 0.114213 | 0.2 | 0.05 | berbeda | kondisi_dari_perilaku_sobol_jangkar_siang0621_20261211.csv |
| IV | surrogate 2140: bobot W1 latih ulang (12 keluaran) | larik (12, 5, 14, 8), rerata -0.0181447 | larik (12, 5, 14, 8), rerata -0.0181447 | 4.01e-07 | 1e-06 | dalam toleransi | surrogate2140_bobot_20261214.npz |
| IV | NUTS ulang M2: median ln_eta (dalam 1 galat MC) | 0 | 1.28004e-05 | 1.28e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang M2: median gamma (dalam 1 galat MC) | 0 | 4.72579e-05 | 4.73e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang M2: median lns (dalam 1 galat MC) | 0 | 8.08609e-05 | 8.09e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang L: median ln_eta (dalam 1 galat MC) | 0 | 1.80706e-05 | 1.81e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang L: median gamma (dalam 1 galat MC) | 0 | 7.23061e-05 | 7.23e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang L: median lns (dalam 1 galat MC) | 0 | 0.000127995 | 0.000128 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang M0 strata 6: median ln_eta (dalam 1 galat MC) | 0 | 1.49894e-05 | 1.5e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang M0 strata 6: median gamma (dalam 1 galat MC) | 0 | 3.1031e-05 | 3.1e-05 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | NUTS ulang M0 strata 6: median lns (dalam 1 galat MC) | 0 | 0.000144337 | 0.000144 | 1 | dalam toleransi | posterior_putaran3 npz |
| IV | M0 strata 6: P6 median dan CrI 90 % (s); naskah menulis 2,65, nilai 2,6446 | larik (3,), rerata 2.14333 | larik (3,), rerata 2.14 | 0.01 | 0.005 | berbeda | naskah Tabel theta |
| IV | theta wakil M0: P1, P6, P7 per kelas | larik (12,), rerata 5.61281 | larik (12,), rerata 5.61281 | 4.37e-07 | 0.0001 | dalam toleransi | theta_putaran3_20261214.npz (npz float32) |
| IV | theta wakil L: P1, P6, P7 per kelas | larik (12,), rerata 5.34723 | larik (12,), rerata 5.34723 | 2.09e-07 | 0.0001 | dalam toleransi | theta_putaran3_20261214.npz (npz float32) |
| IV | theta wakil M2: P1, P6, P7 per kelas | larik (12,), rerata 5.27323 | larik (12,), rerata 5.27323 | 3.68e-07 | 0.0001 | dalam toleransi | theta_putaran3_20261214.npz (npz float32) |
