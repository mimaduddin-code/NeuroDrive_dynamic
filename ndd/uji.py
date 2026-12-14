# -*- coding: utf-8 -*-
"""Pencatat uji reproduksi: membandingkan nilai hasil tulis ulang dengan nilai asli (berkas hasil atau angka naskah v8).

Status: 'sama' bila selisih mutlak <= 1e-9 (atau label identik), 'dalam toleransi' bila <= toleransi, selain itu 'berbeda'.
"""
import numpy as np
import pandas as pd


class Pencatat:
    def __init__(self, tahap):
        self.tahap, self.baris = tahap, []

    def cek(self, nama, asli, baru, toleransi=0.0, satuan='', sumber=''):
        if isinstance(asli, str) or isinstance(baru, str):
            beda = 0.0 if str(asli) == str(baru) else np.inf
        else:
            a, b = np.asarray(asli, float), np.asarray(baru, float)
            beda = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
        status = 'sama' if beda <= 1e-9 else ('dalam toleransi' if beda <= toleransi else 'berbeda')
        self.baris.append(dict(tahap=self.tahap, besaran=nama, asli=_ringkas(asli), tulis_ulang=_ringkas(baru), selisih_maks=beda,
                               toleransi=toleransi, satuan=satuan, status=status, sumber_asli=sumber))
        print(f'[{status:15s}] {nama}: asli {_ringkas(asli)} | tulis ulang {_ringkas(baru)} | selisih {beda:.3g}')
        return status

    def tabel(self):
        return pd.DataFrame(self.baris)

    def simpan(self, path):
        self.tabel().to_csv(path, index=False)


def _ringkas(x):
    if isinstance(x, str):
        return x
    a = np.asarray(x, float)
    if a.size == 1:
        return f'{float(a):.6g}'
    return f'larik {a.shape}, rerata {np.nanmean(a):.6g}'
