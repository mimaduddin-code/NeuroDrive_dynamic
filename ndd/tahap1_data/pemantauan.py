# -*- coding: utf-8 -*-
"""Langkah 1: pemantauan kontinu waktu tempuh Google (naskah v8, subbab Continuous Monitoring).

Data mentah: satu lembar per lengan (Utara, Timur, Selatan, Barat) dari Google Apps Script, kolom tanggal serial
Excel, t500 (titik 496-502 m ke garis henti) dan t50 (titik +-50 m ke garis henti), detik.
"""
import io, os, zipfile
import numpy as np
import pandas as pd
from .. import konfigurasi as K


def baca_zip_google(zip_path):
    """Baca ekspor lembar Google (zip berisi Utara.csv, Timur.csv, Selatan.csv, Barat.csv; 3 baris kepala).

    Keluaran: DataFrame lengan, ser, t500, t50, waktu (urutan lengan Utara, Timur, Selatan, Barat)."""
    z = zipfile.ZipFile(zip_path); parts = []
    for arm in ['Utara', 'Timur', 'Selatan', 'Barat']:
        nm = [n for n in z.namelist() if os.path.basename(n).lower() == arm.lower() + '.csv']
        if not nm:
            raise FileNotFoundError(arm + '.csv tidak ada di zip')
        df = pd.read_csv(io.BytesIO(z.read(nm[0])), header=None, skiprows=3, usecols=[0, 1, 2], names=['ser', 't500', 't50'])
        for c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['waktu'] = (pd.to_datetime('1899-12-30') + pd.to_timedelta(df['ser'], unit='D')).dt.round('s')
        df.insert(0, 'lengan', arm); parts.append(df)
    return pd.concat(parts, ignore_index=True)


def baca_mentah_csv(path):
    """Baca sp_caritas_mentah_20261209.csv (gabungan empat lembar: lengan, ser, waktu, t500, t50; 30.191 baris)."""
    df = pd.read_csv(path, parse_dates=['waktu'])
    return df[['lengan', 'ser', 't500', 't50', 'waktu']]


def baca_open_meteo(path, ambang_mm=0.1):
    """Hujan per jam Open-Meteo (-2,99; 104,78; reanalisis). hujan = presipitasi >= 0,1 mm; basah = hujan pada jam itu
    atau satu jam sebelumnya (naskah v8, subbab Continuous Monitoring)."""
    h = pd.read_csv(path, skiprows=3, parse_dates=['time']).rename(
        columns={'time': 'jam', 'precipitation (mm)': 'presip_mm', 'rain (mm)': 'hujan_mm'})
    h['hujan'] = h.presip_mm >= ambang_mm
    h['basah'] = h.hujan | h.hujan.shift(1, fill_value=False)
    return h


def hujan_per_bulan(h):
    """Ringkasan hujan per bulan (berkas hujan_per_bulan_openmeteo_20261209.csv)."""
    h = h.copy(); h['bulan'] = h.jam.dt.strftime('%Y-%m'); h['siang'] = (h.jam.dt.hour >= 6) & (h.jam.dt.hour < 21)
    harian = h.groupby(h.jam.dt.date).presip_mm.sum()
    B = h.groupby('bulan').agg(jam_data=('presip_mm', 'count'), presip_total_mm=('presip_mm', 'sum'), jam_hujan=('hujan', 'sum'))
    B['hari_hujan_ge1mm'] = harian.groupby(pd.to_datetime(harian.index).strftime('%Y-%m')).apply(lambda s: (s >= 1).sum())
    B['porsi_jam_hujan_siang_pct'] = h[h.siang].groupby('bulan').hujan.mean().mul(100)
    return B.round(1)


def bersihkan(raw):
    """Buang rekaman nol, kosong, atau tidak wajar (t50 <= 0 atau t500 <= t50). 30.191 -> 30.177 rekaman."""
    return raw[(raw.t50 > 0) & (raw.t500 > raw.t50)].copy()


def bobot_waktu(df, kol_lengan='lengan', kol_waktu='waktu', maks=K.BOBOT_MAKS_S):
    """Bobot tiap rekaman = setengah selang ke rekaman sebelum + setengah selang ke rekaman sesudah (masing-masing
    dibatasi `maks` detik), dihitung per lengan pada deret yang diurutkan menurut waktu. Indeks keluaran = indeks df."""
    o = np.lexsort((df[kol_waktu].values, df[kol_lengan].values))
    t = df.iloc[o][[kol_lengan, kol_waktu]]
    nx = t.groupby(kol_lengan)[kol_waktu].shift(-1); pv = t.groupby(kol_lengan)[kol_waktu].shift(1)
    w = ((nx - t[kol_waktu]).dt.total_seconds().fillna(0).clip(upper=maks)
         + (t[kol_waktu] - pv).dt.total_seconds().fillna(0).clip(upper=maks)) / 2
    return pd.Series(w.values, index=t.index).reindex(df.index)


def masker_siang(waktu, jam=K.JAM_SIANG):
    """True untuk rekaman pukul 06.00-20.59 (jendela target)."""
    h = pd.to_datetime(pd.Series(waktu)).dt.hour.values
    return (h >= jam[0]) & (h < jam[1])


def ringkas_cakupan(df):
    """Ringkasan cakupan pemantauan per lengan: rekaman, hari, jam berisi per hari (06-21), selang > 2 jam."""
    d = df.sort_values(['lengan', 'waktu']).copy(); d['tgl'] = d.waktu.dt.normalize(); d['jam'] = d.waktu.dt.hour
    rows = []
    for a, g in d.groupby('lengan'):
        sg = g[(g.jam >= 6) & (g.jam < 21)]
        jam_per_hari = sg.groupby('tgl').jam.nunique()
        celah = (g.waktu.diff().dt.total_seconds() > 7200).sum()
        malam = int((g[(g.jam >= K.JAM_MALAM[0]) | (g.jam < K.JAM_MALAM[1])].groupby('tgl').size() >= K.MIN_MALAM).sum())
        rows.append(dict(lengan=a, rekaman=len(g), hari=g.tgl.nunique(), hari_dengan_Vf_malam=malam,
                         jam_berisi_median=float(jam_per_hari.median()), jam_berisi_min=int(jam_per_hari.min()), selang_lebih_2jam=int(celah)))
    return pd.DataFrame(rows)
