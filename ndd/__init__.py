# -*- coding: utf-8 -*-
"""ndd: pustaka NeuroDrive Dinamis (paper 2), tulis ulang per sub-proses mengikuti diagram alir penelitian v10.

Tahap I   ndd.tahap1_data      pemantauan Google, proksi (Pers. 1-3), kelas kondisi, target, set sintetis
Tahap II  ndd.tahap2_konsepA   desain LHS800 dan D4, runner VISSIM COM, pembacaan hasil, surrogate 14-8-1,
                               sensitivitas (Sobol, PRCC, Olden), identifiabilitas d*, kalibrasi cepat, jangkar permintaan
Tahap III ndd.tahap3_konsepB   desain B300, pembaca profil, faktor kappa, theta_B
Tahap IV  ndd.tahap4_kalibrasi kalibrasi Bayes (M0 strata P1 + bridge sampling, L, M2), validasi, triangulasi, uji H0b

Konfigurasi bersama: ndd.konfigurasi. Setiap fungsi menyebut persamaan atau bagian naskah v8 yang diwujudkannya.
"""
__version__ = '1.0.0-20261214'
