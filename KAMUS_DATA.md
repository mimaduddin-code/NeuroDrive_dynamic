# Kamus data NeuroDrive (paper 2)

Satuan: s (detik), m (meter), kend/jam. Lengan: Barat (Kapten A. Rivai), Utara (Jend. Sudirman Utara), Timur (Veteran),
Selatan (Jend. Sudirman Selatan); urutan baku `Barat, Utara, Timur, Selatan` (= volume_scale_1..4 dan VehicleInput 1..4).
Kelas: lenggang (free-flowing), normal, padat (congested), jenuh (saturated).

## Tahap I

| Berkas | Isi dan kolom |
| --- | --- |
| `tahap1/l01_google_mentah/sp_caritas_mentah_20261209.csv` | Rekaman Google mentah (30.191): `lengan`, `ser`, `t500` (s, waktu tempuh 500 m), `t50` (s, 50 m terakhir), `waktu`. Hanya t50 dan t500 yang disimpan dari setiap respons layanan waktu tempuh. |
| `tahap1/l01_google_mentah/open-meteo-2.99S104.78E9m.csv` | Presipitasi per jam Open-Meteo; jam basah = hujan >= 0,1 mm pada jam itu atau sebelumnya. |
| `tahap1/l02_l03_proksi_kelas_target/proksi_per_rekaman_20261209_v2.csv` | Proksi per rekaman (30.177): `t50`, `t500`, `Vf_dari_malam_hari_itu`, `tundaan_s` (Pers. 2), `dt50_s`, `antrean_m` (Pers. 3), `antrean_little_m`, `delta`, `rho`, `kelas`, `vol_greenshields_hulu_kend`, `vol_terbatas_c`, `vol_inversi_antrean_kend`, `x_webster`, `vol_webster_kend`, `V_up_kmh`, `Vf_kmh`. |
| `tahap1/l02_l03_proksi_kelas_target/target_per_lengan_kelas_siang_bobotwaktu_20261209_v3.csv` | Target per lengan x kelas, 06.00-20.59, median berbobot waktu: `n`, `hari`, `jam_setara`, `porsi_waktu_pct`, `porsi_rekaman_pct`, `antrean_med/p25/p75`, `tundaan_med/p25/p75`, `delta_med`, `rho_med`, `vol_inv_med` (Tabel 3). |
| `tahap1/l04_set_sintetis/sintesis20_rekaman_20261214.npz` | 20 set sintetis beku: `tundaan_s_r`, `antrean_m_r`, `vol_inv_r`, `kelas_r` untuk r = 0..19 (urutan baris = proksi_per_rekaman_v2). |
| `tahap1/l04_set_sintetis/sintesis_galat5pct_seed20261209_v2.csv` | Satu set sintetis galat 5 % (dasar jangkar): `t50_sintesis`, `t500_sintesis`, `sigma_galat`, `tundaan_sintesis_s`, `antrean_sintesis_m`, `kelas_sintesis`, `vol_inversi_sintesis_kend`, `vol_webster_sintesis_kend`. |

## Hasil VISSIM (`vissim/`, 2.200 run, tidak diubah)

| Folder | Run | Isi `desain` | Tahap/langkah |
| --- | --- | --- | --- |
| `II_l06_l07_LHS800_800run/hasil_lhs800.jsonl` | 800 | P1-P10, volume_scale_1..4 (benih 42) | II, 6-7 |
| `II_putaran1_verifikasi_40run/hasil_verifikasi.jsonl` | 40 | + model (M0, M1), varian, kelas, seed 42-46 | II, putaran 1 |
| `III_B2_B300_1200run/hasil_profilB.jsonl` | 1.200 | + set_id 1-300, kelas, seed 1001-1300 | III, B2 |
| `IV_l13_putaran2_100run/hasil_profilB.jsonl` | 100 | + model (M0_rendah, M0_tinggi, L, M2, B5_akhir), varian, kelas, seed | IV, 13 putaran 2 |
| `IV_l13_putaran3_60run/hasil_profilB.jsonl` | 60 | + model (M0, L, M2), kelas, seed 42-46 | IV, 13 putaran 3 |

Setiap baris jsonl: `run_id`, `durasi_s`, `waktu_selesai`, `desain`, `benih_diminta`/`benih_dipakai` (kecuali LHS800),
`mop` (per pendekat: `queue_len`, `queue_len_max`, `delay` dan `travel_time` seksi lama 250 m, `volume` kend/jam),
`ekstra` (`ttN_s`, `ttN_kend`, `dmN_s`; N = 5-8 seksi 50 m, 9-12 seluruh lengan). Periode 3.600 s, pemanasan 900 s.
`log_kampanye.txt` di tiap folder adalah log pengawas kampanye.

`hasil/vissim_2200run_per_lengan.csv.gz` (dibuat `02_tahap2_konsep_a.py`): satu baris per run x lengan (8.800 baris):
`kampanye`, `run_id`, `benih`, `lengan`, `P1`-`P10`, `skala_permintaan`, `permintaan_kend_jam`, `d500`/`t500`/`n500`
(seluruh lengan), `d50`/`t50`/`n50` (50 m), `q` (antrean rata-rata), `q_maks`, `vol`, `d250`/`t250` (seksi lama),
`durasi_run_s`, `tahap`, `langkah`, dan bila ada `model`, `varian`, `kelas`, `seed`, `set_id`.

## Tahap II-IV (berkas hasil asli 9-14 Des 2026)

| Folder | Isi |
| --- | --- |
| `tahap2/l05_desain_lhs800` | Desain LHS 800 titik. |
| `tahap2/l08_l09_surrogate` | Data latih dan kelas, kinerja CV per keluaran, banding arsitektur, galat per pita, kurva belajar (800 titik) dan kurva belajar per titik (764 titik). |
| `tahap2/l10_sensitivitas` | Sobol global, Sobol bersyarat kelas, pengaruh utama kuartil, permintaan wakil, PRCC VISSIM, Olden, peran neuron, uji silang. |
| `tahap2/l11_identifiabilitas` | Laplace d*, elastisitas d*, kurva tundaan-d*, hitungan P8-P10 (Pers. pkji). |
| `tahap2/putaran1_kalibrasi_cepat` | Kandidat DE, ringkasan opsi 1-3, desain dan hasil verifikasi 40 run, uji operator pengamatan. |
| `tahap2/jangkar_dan_arah` | Jangkar tiga target, ketersediaan, kondisi <-> perilaku, jenis jangkar, uji ANN terbalik, uji infill. |
| `tahap3/B1_desain_b300` | Desain B300 dan ramalan kelasnya, jangkar lenggang 06. |
| `tahap3/B3_B4_kurva_belajar` | Pemantauan kurva belajar per 10 set, uji profil konsep B, batas bawah tundaan lenggang. |
| `tahap3/B5_pembaca_akhir` | Kurva belajar pembaca akhir, kappa d50, theta_B bersama dan per kelas, profil Google d50/d500, cakupan masukan. |
| `tahap4/l12_kalibrasi_bayes` | Posterior putaran 3 (`posterior_putaran3_{M0_strata,L,M2}_20261214.npz`, float32), theta wakil, bobot surrogate 2.140 (`surrogate2140_bobot_20261214.npz`), CV surrogate 840 dan 2.140, ringkasan putaran 1-2. |
| `tahap4/l13_desain_run_ulang` | Desain run ulang putaran 2 (`desain_langkah13_v3`) dan putaran 3. |
| `tahap4/l14_validasi` | Rerata lima benih, kriteria langkah 14 per theta, operator antrean, validasi 20 set tahap II-IV (ringkas dan per sel). |
| `tahap4/triangulasi`, `tahap4/l15_uji_H0b` | Triangulasi theta_A-theta_B; WAIC, kontras, VISSIM satu theta lawan per kelas. |

Kunci npz posterior: bersarang dipisah `__`. M0: `{j}__s__{u,eps,lns,ln_eta,gamma}` (rantai x tarikan x ...), `{j}__logZ`
(3 benih bridge), `{j}__rhat`, `{j}__ess`, `{j}__div`, `{j}__detik` untuk j = 2..10. L dan M2: `s__{situs}` dan
`rhat`, `ess`, `div`, `detik`; situs L: a, b, a1, b1, eps, lns, ln_eta, gamma, u2, w (P(P1_k = j)), EP1; situs M2: u0, tau,
z, mu1, sig_h, eps, lns, ln_eta, gamma, u2, w, EP1. Baca dengan `ndd.tahap4_kalibrasi.posterior.muat_npz`.
Bobot surrogate: `{keluaran}__{mx,sx,mt,st,W1,b1,W2,b2}`; baca dengan `ndd.tahap4_kalibrasi.surrogate2140.muat_npz`.

## Tidak disalin

Pickle antara putaran 2 (sekitar 150 MB) dan berkas `.sdf` VISSIM (basis data run terakhir) tidak disertakan.
