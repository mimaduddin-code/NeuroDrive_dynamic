# Peta alur: langkah diagram v10, fungsi, data, hasil, dan bagian naskah

Diagram acuan: alur penelitian NeuroDrive v10 (Gambar 1 naskah). Kolom "Bagian naskah" mengacu ke naskah yang dikirim ke JETS.
Fungsi ditulis `modul.fungsi` relatif terhadap `ndd/`. Data relatif terhadap `data/` dan `vissim/`. Hasil ditulis ke
`hasil/tahapN/` oleh skrip `jalankan/`.

## Tahap I: data dan kondisi (`jalankan/01_tahap1_data.py`)

| Langkah | Fungsi | Data masukan | Hasil | Bagian naskah |
| --- | --- | --- | --- | --- |
| 0 Jaringan VISSIM | `tahap2_konsep_a.vissim_com.siapkan_jaringan` (seksi TT/DM 5-12) | `tahap1/l00_jaringan_vissim/charitas_p2.inpx`, `.layx`, `.sig` | jaringan kampanye (sama untuk 5 kampanye) | Study Site; VISSIM Model |
| 1 Pemantauan Google | `tahap1_data.pemantauan.baca_mentah_csv`, `bersihkan`, `ringkas_cakupan`, `baca_open_meteo`, `hujan_per_bulan` | `tahap1/l01_google_mentah/` | `cakupan_pemantauan.csv`, `hujan_per_bulan_openmeteo.csv` | Monitoring (30.191 / 30.177 rekaman, 112 hari) |
| 2 Proksi | `tahap1_data.proksi.parameter_lengan`, `kecepatan_arus_bebas`, `proksi_per_rekaman` | rekaman bersih | `proksi_per_rekaman.csv`, `parameter_lengan.json` | Pers. 1-3 |
| 3 Empat kelas, target | `tahap1_data.proksi.kelas_kondisi`, `ambang_delta_setara`; `tahap1_data.target.target_per_kelas`, `porsi_kelas_per_jam`, `porsi_kelas_per_bulan`, `kelas_menurut_hujan` | proksi | `target_per_lengan_kelas_siang_bobotwaktu.csv`, porsi kelas, kelas menurut hujan | Condition Classes; Tabel 3; Gambar 3 |
| 4 Set sintetis | `tahap1_data.sintetis.galat_sintetis`, `set_sintetis`, `target_replikasi` | rekaman bersih, benih 20261209 + r | `sintesis20_rekaman.npz` | Synthetic Replicates |

## Tahap II: konsep A (`jalankan/02_tahap2_konsep_a.py`, `02b_tahap2_jangkar.py`)

| Langkah | Fungsi | Data masukan | Hasil | Bagian naskah |
| --- | --- | --- | --- | --- |
| 5 LHS800 | `tahap2_konsep_a.desain.desain_lhs`, `langgar_d4` | rentang P1-P10, skala permintaan | desain 800 titik (identik dengan asli) | Training Data |
| 6-7 VISSIM COM | `tahap2_konsep_a.vissim_com.buka_vissim`, `terapkan_parameter`, `terapkan_permintaan`, `jalankan_titik`, `uji_kering` | desain | rekaman jsonl | VISSIM Model |
| 6-7 Pembaca hasil | `tahap2_konsep_a.hasil_vissim.baca_jsonl`, `tabel_lebar`, `tabel_panjang`, `tabel_gabungan`, `rerata_benih` | `vissim/` (5 kampanye, 2.200 run) | `hasil/vissim_2200run_per_lengan.csv.gz` | Training Data |
| 8 Surrogate 14-8-1 | `tahap2_konsep_a.surrogate.Ens`, `validasi_silang`, `kurva_belajar`, `latih_final` | data latih 800 titik | `surrogate_kinerja_per_keluaran.csv`, `surrogate_banding_arsitektur.csv`, `surrogate_kurva_belajar.csv` | Neural Network Surrogates; Surrogate Performance; Gambar 4 |
| 9 Mutu surrogate | `tahap2_konsep_a.surrogate.kinerja_per_keluaran`, `banding_arsitektur`, `galat_per_pita` | ramalan luar-lipatan | idem, `surrogate_galat_per_pita.csv` | Surrogate Performance |
| 10 Sobol, PRCC, Olden | `tahap2_konsep_a.sensitivitas.kelas_lhs`, `sobol_global`, `sobol_bersyarat_kelas`, `prcc_vissim_per_kelas`, `olden`, `uji_silang` | surrogate final, keluaran VISSIM | `sobol_global.csv`, `sobol_kelas.csv`, `pengaruh_utama.csv`, `prcc_vissim_per_kelas.csv`, `bobot_olden.csv`, `uji_silang_*.csv` | Sensitivity; Parameter Influence; Tabel kelas, Tabel silang; Gambar 5-7 |
| 11 Identifiabilitas d* | `tahap2_konsep_a.identifiabilitas.Laplace` | surrogate final, RMSE_log CV | `identifiabilitas_dstar_laplace.csv`, `elastisitas_dstar.csv`, `kurva_dstar.csv` | Identifiability of d*; Gambar 8 |
| Putaran 1: kalibrasi cepat | `tahap2_konsep_a.kalibrasi_cepat.BiayaPutaran1`, `evolusi_diferensial`, `ringkas_verifikasi`, `tabel_verifikasi`; `desain.desain_verifikasi` | surrogate 800, target v3, kandidat | `verifikasi_ringkas_per_skenario.csv`, `tabel_verifikasi_putaran1.csv` | Round 1; Tabel verifikasi; Gambar 9 |
| Putaran 1: jangkar dan arah | `tahap2_konsep_a.surrogate.latih_matriks`, `SurrMatriks`; `tahap2_konsep_a.jangkar.Jangkar` | surrogate 840, set sintetis galat 5 % | `ketersediaan_jangkar_3target_siang0621.csv`, `kondisi_dari_perilaku_*.csv`, `perilaku_dari_kondisi_*.csv` | Demand Anchor and Direction; Tabel arah |

## Tahap III: konsep B (`jalankan/03_tahap3_konsep_b.py`)

| Langkah | Fungsi | Data masukan | Hasil | Bagian naskah |
| --- | --- | --- | --- | --- |
| B1 Desain B300 | `tahap3_konsep_b.desain.cek_desain` (desain asli), `desain_b300` (susunan ulang, tidak identik) | `tahap3/B1_desain_b300/desain_profilB_300set_20261211.csv` | sifat desain | Training Data (B300) |
| B2 Kampanye | `tahap2_konsep_a.hasil_vissim` | `vissim/III_B2_B300_1200run/` | tabel gabungan | Training Data |
| B3-B4 Pembaca, kurva belajar | `tahap3_konsep_b.pembaca.data_b300`, `latih`, `cv_bersama`, `cv_kelas`, `kurva_belajar` | 1.200 run B300 | `pembaca_B_kurva_belajar.csv` | Calibration: Concept B |
| B5 Kappa, theta_B | `tahap3_konsep_b.pembaca.kappa_d50`, `theta_b` | profil Google d50/d500, kappa | `thetaB_bersama.csv`, `thetaB_per_kelas.csv`, `thetaB_cakupan.csv` | Bayesian Calibration and Concept B; Tabel theta |

## Tahap IV: kalibrasi Bayes dan validasi (`jalankan/04_tahap4_kalibrasi_validasi.py`)

| Langkah | Fungsi | Data masukan | Hasil | Bagian naskah |
| --- | --- | --- | --- | --- |
| 12 Surrogate 2.140 | `tahap4_kalibrasi.surrogate2140.matriks`, `latih_surr`, `validasi_silang`, `sd_kemungkinan` | 4 kampanye (2.140 run) | `surrogate2140_cv.csv` (NDD_SURR=1) | Surrogate Performance |
| 12 Bayes M0, L, M2 | `tahap4_kalibrasi.bayes.siapkan`, `model_disk`, `model_M0_j`, `jalankan_nuts`, `m0_strata`, `bridge_logZ`; `tahap4_kalibrasi.posterior.peluang_P1_M0`, `theta_wakil` | surrogate 2140, target v3, jangkar J21 | `nuts_putaran3_diagnostik.csv`, `theta_wakil_putaran3.csv` | Bayesian Calibration; Tabel theta |
| 13 Run ulang 5 benih | `tahap2_konsep_a.vissim_com` (kampanye), `tahap4_kalibrasi.validasi.baca_runs`, `rerata_vissim` | `tahap4/l13_desain_run_ulang/`, `vissim/IV_l13_*` | rerata lima benih | Validation |
| 14 Kriteria, validasi 20 set | `tahap4_kalibrasi.validasi.validasi_tahap`, `metr`, `antrean_google` | 20 set sintetis, target dasar, operator antrean | `langkah14_validasi_*.csv` | Validation of the Best Parameter Set; Tabel validasi |
| Triangulasi A-B | `tahap4_kalibrasi.h0b.triangulasi` | posterior L, M2; theta_B | `triangulasi_thetaA_thetaB_per_kelas.csv` | Bayesian Calibration and Concept B (15 dari 16) |
| 15 Uji H0b | `tahap4_kalibrasi.h0b.sampel_posterior`, `waic_dan_kontras`; `validasi.vissim_satu_vs_per_kelas` | posterior M0, L, M2; run putaran 3 | `H0b_banding_model_WAIC.csv`, `H0b_kontras_acuan_normal.csv`, `H0b_vissim_satu_vs_per_kelas.csv` | H0b; Discussion |

## Pemeriksaan

`jalankan/uji_reproduksi.py` menggabungkan `hasil/uji_reproduksi_tahap*.csv` menjadi `hasil/uji_reproduksi.csv` dan
`hasil/UJI_REPRODUKSI.md`.
