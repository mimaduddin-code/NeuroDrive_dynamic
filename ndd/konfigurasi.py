# -*- coding: utf-8 -*-
"""Konstanta bersama NeuroDrive Dinamis (simpang Charitas, Palembang).

Sumber nilai:
- geometri (We, L_up, L50): survey_data.json dan baris jarak lembar Google; sinyal: berkas .sig jaringan VISSIM
  (siklus 191 s; survey_data.json mencatat siklus lain dan tidak dipakai);
- komposisi kendaraan lapangan: hitungan 30 September 2026;
- rentang parameter: desain LHS800 (Tabel 2 naskah v8); nilai tetap P2-P5 = bawaan VISSIM, P8-P10 = Pers. (8).
"""
import numpy as np

ARM = ['Barat', 'Utara', 'Timur', 'Selatan']                       # urutan lengan di VISSIM dan surrogate
ARM_EN = dict(Barat='West', Utara='North', Timur='East', Selatan='South')
KEL = ['lenggang', 'normal', 'padat', 'jenuh']                      # free-flowing, normal, congested, saturated
KEL_EN = dict(lenggang='free-flowing', normal='normal', padat='congested', jenuh='saturated')
KEL_UJI = ['normal', 'padat', 'jenuh']                              # 12 sel kriteria langkah 14
PAR = [f'P{i}' for i in range(1, 11)]

# ---------------------------------------------------------------- geometri, sinyal, komposisi (Tabel 1)
GEOMETRI = {
    'Utara':   dict(nama='N-Sudirman', L_up=451.0, L50=50.0, We=7.80, mc=0.646, hv=0.0139, panjang_vissim=306.8),
    'Timur':   dict(nama='E-Veteran',  L_up=450.0, L50=50.0, We=9.55, mc=0.606, hv=0.0010, panjang_vissim=383.9),
    'Selatan': dict(nama='S-Sudirman', L_up=447.0, L50=49.0, We=6.30, mc=0.682, hv=0.0029, panjang_vissim=275.5),
    'Barat':   dict(nama='W-Rivai',    L_up=452.0, L50=50.0, We=9.80, mc=0.633, hv=0.0015, panjang_vissim=404.7),
}
SIKLUS_S = 191.0
HIJAU_S = dict(Barat=46.0, Utara=48.0, Timur=43.0, Selatan=46.0)

SO_PER_M = 1200.0          # arus jenuh dasar per meter lebar efektif, skr/jam hijau (PKJI 2023)
KJ = 200.0                 # kerapatan macet, skr/km/lajur
LEBAR_LAJUR = 3.25         # m per lajur efektif
EMP = dict(MC=0.15, LV=1.0, HV=1.3)

# ---------------------------------------------------------------- pemantauan dan proksi (Pers. 1-3)
JAM_MALAM = (22, 5)        # Vf dari median V_up jam >= 22 atau < 5
MIN_MALAM = 3              # rekaman malam minimum per hari agar Vf hari itu dipakai
RASIO_VJ_ANTREAN = 0.5     # bila V_j >= 0,5 V_f, 50 m terakhir bukan zona antrean
JAM_SIANG = (6, 21)        # jendela target, pukul 06.00-20.59
BOBOT_MAKS_S = 3600.0      # batas setengah selang pada bobot waktu

# ---------------------------------------------------------------- kelas kondisi (README langkah 04, versi 2)
AMBANG_RHO = (0.7, 1.0)                 # padat 0,7 <= rho < 1; jenuh rho >= 1
AMBANG_DELTA_LENGGANG = 1.0             # lenggang delta <= 1 (bila rho < 0,7)
AMBANG_DELTA_BARAT = (3.0442, 4.8802)   # Barat: median delta tiga lengan lain pada rho 0,7 dan 1,0 (+-0,05), semua jam;
                                        # hasil proksi.ambang_delta_setara, dilaporkan 3,04 dan 4,88
AMBANG_DELTA_BARAT_SINTETIS = (3.04, 4.88)  # set sintetis beku (14 Des) dibuat dengan ambang dibulatkan; dipertahankan agar
                                            # set identik dengan berkas sintesis20_rekaman_20261214.npz (selisih kelas 86 rekaman)

# ---------------------------------------------------------------- set sintetis (langkah 4)
SEED_SINTETIS = 20261209
R_SINTETIS = 20
SIGMA_GALAT = (0.03, 0.07)
KORELASI_GALAT = 0.5
GALAT_REKAMAN = 0.05       # suku galat rekaman pada fungsi kemungkinan

# ---------------------------------------------------------------- ruang parameter (Tabel 2)
LO = np.array([1, 50, 0, 20, 0, 0, 0, 0.3, 0.2, 0.5], float)
HI = np.array([10, 400, 20, 250, 20, 3, 10, 1.0, 1.0, 5.0], float)
SKALA_LO = np.array([0.60, 0.60, 0.60, 0.60])
SKALA_HI = np.array([4.18, 8.30, 4.72, 3.51])
BAWAAN_VISSIM = dict(P1=2, P2=250.0, P3=0.0, P4=150.0, P5=0.0, P6=0.0, P7=0.0, P8=2.0, P9=2.0, P10=3.0)
TETAP = dict(P2=250.0, P3=0.0, P4=150.0, P5=0.0, P8=0.6, P9=0.2, P10=1.47)    # kalibrasi akhir (putaran 2-3)
D4_P3_MIN = 10.0           # domain D4: P1 >= 2, atau P1 = 1 dengan P3 >= 10 m

# volume (kend/jam) per satu satuan skala permintaan: volume survei 30/9 dibagi skala yang mereproduksinya
VOL_PER_SKALA = np.array([2893.0, 3872.0, 2194.0, 3815.0]) / np.array([3.57, 5.33, 4.05, 2.14])

# ---------------------------------------------------------------- kriteria langkah 14 (tidak diubah)
KRITERIA = dict(MAPE=15.0, R2=0.85, U=0.2)
