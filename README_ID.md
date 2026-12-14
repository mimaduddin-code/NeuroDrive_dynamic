# NeuroDrive: kode, data, dan uji reproduksi (paper 2)

Repositori ini memuat kode dan data naskah "NeuroDrive: Dynamic Condition-Classified Calibration of VISSIM Driver Behaviour
from Continuous Crowdsourced Travel Times" (dikirim ke Journal of Engineering and Technological Sciences, ITB). Setiap
sub-proses ditulis sebagai satu fungsi di pustaka `ndd/`, dijalankan oleh satu skrip per tahap di `jalankan/`, dan diuji
terhadap berkas hasil asli (9-14 Des 2026). Penulis: Aztri Yuli Kurnia, Joni Arliansyah, Edi Kadarsa, Muhammad Imaduddin.
Versi bahasa Inggris: `README.md`.

## Isi

| Folder / berkas | Isi |
| --- | --- |
| `ndd/` | Pustaka: `konfigurasi.py` (semua konstanta: geometri, siklus, rentang, ambang, benih, kriteria), `uji.py` (pencatat uji reproduksi), `tahap1_data/`, `tahap2_konsep_a/`, `tahap3_konsep_b/`, `tahap4_kalibrasi/`. |
| `jalankan/` | `00_manifest.py` (MANIFEST repo), `01_tahap1_data.py`, `02_tahap2_konsep_a.py`, `02b_tahap2_jangkar.py`, `03_tahap3_konsep_b.py`, `04_tahap4_kalibrasi_validasi.py`, `uji_reproduksi.py`. |
| `data/` | Data masukan dan hasil asli per tahap dan langkah (lihat `KAMUS_DATA.md`). |
| `vissim/` | Lima kampanye VISSIM (2.200 run) dalam jsonl asli tanpa perubahan, dengan log pengawasnya. |
| `MANIFEST.csv` | Semua berkas repo dengan SHA-256, ukuran, tahap dan langkah diagram alir (dibuat oleh `jalankan/00_manifest.py`). |
| `PETA_ALUR.md` | Langkah -> fungsi -> data -> hasil -> bagian naskah. |
| `KAMUS_DATA.md` | Isi dan kolom berkas data utama, kunci npz posterior dan surrogate. |
| `requirements.txt` | Versi paket Python saat uji reproduksi. |

## Menjalankan

Dari folder paket (Python 3.10 atau lebih baru):

```
pip install -r requirements.txt
python jalankan/01_tahap1_data.py                 # tahap I, sekitar 10 detik (numpy, pandas)
python jalankan/02_tahap2_konsep_a.py             # tahap II, sekitar 3-5 menit pada 2 inti (cache di hasil/.cache)
python jalankan/02b_tahap2_jangkar.py             # jangkar tiga target, sekitar 10 menit
python jalankan/03_tahap3_konsep_b.py             # tahap III, sekitar 30-60 menit
python jalankan/04_tahap4_kalibrasi_validasi.py   # tahap IV dari posterior tersimpan, beberapa detik
python jalankan/uji_reproduksi.py                 # gabungan uji: hasil/uji_reproduksi.csv dan hasil/UJI_REPRODUKSI.md
```

Variabel lingkungan: `NDD_HASIL` (folder keluaran, bawaan `hasil/`), `NDD_DATA` (folder yang berisi `data/` dan `vissim/`,
bawaan folder paket), `NDD_JOBS` (proses paralel tahap II). Tahap IV: `NDD_SURR=1` melatih ulang surrogate 2.140 run dan
validasi silangnya; `NDD_NUTS=1` menjalankan ulang NUTS putaran 3 (butuh jax dan numpyro, 1-3 jam). Tahap III:
`NDD_POSTERIOR_M2P2` dan `NDD_SURR840` untuk menghitung ulang kappa dari posterior M2 putaran 2 (pickle putaran 2 tidak
disalin ke paket; tanpa keduanya kappa diambil dari berkas B5 akhir).

Posterior dan bobot surrogate di `data/tahap4/l12_kalibrasi_bayes/` disimpan float32 (hemat ruang); angka turunannya
(theta wakil, WAIC, kontras, triangulasi, validasi) cocok dengan berkas asli dalam 1e-4. Untuk NUTS ulang yang mengikuti
jalur asli, pakai `NDD_SURR=1 NDD_NUTS=1 NDD_HASIL=hasil/nuts_ulang` sehingga NUTS memakai bobot float64 hasil latih ulang
(identik dengan aslinya); `uji_reproduksi.py` memakai `hasil/nuts_ulang/uji_reproduksi_tahap4.csv` bila berkas itu ada.

Runner VISSIM COM (`ndd/tahap2_konsep_a/vissim_com.py`) hanya berjalan di Windows dengan VISSIM 8 dan pywin32; di paket ini
ia diuji kering dengan objek COM tiruan. Paket tidak menjalankan simulasi VISSIM baru.

## Status uji reproduksi

Ringkasan lengkap per cek ada di `hasil/UJI_REPRODUKSI.md` setelah skrip dijalankan. Toleransi (keputusan rencana):
R2 surrogate +-0,005, MAPE +-0,3 poin, median posterior +-1 galat Monte Carlo; validasi dan Sobol berbenih identik.

- Tahap I: semua cek identik (30.191/30.177 rekaman, proksi, kelas, Tabel 3, kelas menurut hujan, 20 set sintetis).
- Tahap II: identik untuk desain LHS800, pembacaan 2.200 run, surrogate CV dan banding arsitektur, kurva belajar,
  Laplace d*, kelas titik-lengan, Sobol global dan bersyarat, PRCC, Olden, uji silang 70 dari 75, verifikasi 40 run.
- Tahap III: semua 23 cek identik (sifat desain B300 yang dijalankan, kecocokan jsonl dan benih, pembaca konsep B, kappa,
  theta_B). Pembangkit desain B300 sendiri tidak identik (bagian berikut, butir 3).
- Tahap IV dengan NUTS ulang (`hasil/nuts_ulang/`, 14 Des 2026): surrogate 2.140 run dilatih ulang identik; NUTS putaran 3
  menghasilkan sampel M2 dan L serta logZ sembilan strata M0 yang identik bit dengan pickle asli setelah sd kemungkinan
  diambil dari berkas CV asli (CV latih ulang berbeda 1e-16, cukup untuk memisahkan lintasan NUTS). Diagnostik: M2 R-hat
  1,0013, ESS 3.470, 0 divergensi; L R-hat 1,0011, ESS 2.143, 53 divergensi; P(P1 = 6) M0 = 0,31.
- Jumlah (hasil/UJI_REPRODUKSI.md): 132 cek; tahap I 14 sama, 1 dalam toleransi; II 45, 4, 6 berbeda; III 23; IV 25, 13,
  1 berbeda. Satu-satunya beda tahap IV adalah salah tulis naskah v8 (CrI P6 2,65; nilai 2,6446), sudah dikoreksi di
  draf v9. Enam beda tahap II berasal dari fungsi biaya putaran 1 dan jangkar tiga target (lihat bagian berikut).

## Uji salinan bersih repo (14 Des 2026)

Salinan bersih repo dijalankan ulang (numpy 2.5.3, scikit-learn 1.9.1, OpenBLAS kernel SkylakeX). Semua cek berstatus
sama dengan hasil tersimpan: tahap I 15 cek, tahap II 45, jangkar 9, tahap III 22, tahap IV 24. Dua cek dilewati karena
butuh berkas antara yang tidak disertakan (posterior M2 putaran 2 dan pickle surrogate 840 run).

## Kepekaan surrogate tahap II terhadap pustaka aljabar linear

Tahap II melatih ulang surrogate 800 titik (MLP scikit-learn, L-BFGS) yang peka terhadap pembulatan pustaka aljabar
linear. Hasil tersimpan dibuat dengan numpy 2.5.3 dan OpenBLAS 0.3.34 kernel SkylakeX (Intel Xeon). Pada mesin yang sama,
memaksa kernel Haswell (`OPENBLAS_CORETYPE=Haswell`) menggeser R2 CV surrogate hingga 0,006, indeks Sobol total hingga
0,10, dan bobot Olden hingga 19 poin persen; 11 dari 45 cek tahap II keluar toleransi. Prosesor lain dapat berperilaku
serupa; nilai asli di `data/tahap2/` tetap menjadi acuan.

## Bagian yang tidak dapat direproduksi penuh

1. **Fungsi biaya evolusi diferensial putaran 1.** Skrip asli (10 Des) tidak tersimpan. `kalibrasi_cepat.BiayaPutaran1`
   disusun ulang dari README kandidat: bagian data J pada kandidat M0 cocok (143,7 lawan 143,1), bagian prior permintaan
   tidak (J total 160,1 lawan 167,8). Angka J naskah tetap dari berkas asli.
2. **Jangkar tiga target.** Aslinya memakai modul `kalibrasi_akhir_inti` dan `surrogate_penuh_840run.pkl` akun Team yang
   tidak tersimpan. Tulis ulang memakai surrogate 840 resep sel 40 (identik dengan surrogate840_ulang.pkl): kelas normal
   sampai jenuh selisih volume jangkar <= 0,6 %, kelas lenggang -15 % sampai +41 % (permukaan biaya lenggang datar, dan
   target lenggang berada di bawah tundaan minimum VISSIM). Kesimpulan naskah (jangkar naik dari
   lenggang ke jenuh, target lenggang di bawah pita theta di sebagian besar lengan, |z| <= 0,34) tetap; berkas asli menjadi
   acuan angka.
3. **Desain B300.** Pembangkit asli (akun Team) tidak tersimpan; `tahap3_konsep_b.desain.desain_b300` disusun dari README
   dan tidak identik. Desain asli yang dijalankan disertakan dan sifatnya diperiksa (`cek_desain`).
4. **Surrogate 840 run** peka terhadap selisih masukan 6e-14 (L-BFGS, tol 1e-7): dilatih dari nilai CSV data latih, ia
   identik dengan `surrogate840_ulang.pkl`; dilatih dari jsonl, bobotnya berbeda. Skrip 02b memakai CSV.

## Lisensi

Kode (`ndd/`, `jalankan/`): MIT (`LICENSE`). Data, jaringan VISSIM, hasil, dan dokumentasi: CC BY 4.0 (`LICENSE-DATA.md`).
