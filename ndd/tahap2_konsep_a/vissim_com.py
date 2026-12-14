# -*- coding: utf-8 -*-
"""Langkah 6-7 (dan B2, 13): menjalankan VISSIM 8 lewat COM, satu titik desain per run.

Disarikan dari modul paper 1 yang dipakai worker kampanye (neurodrivez3/vissim_com.py, config.py) dan dari
p2_siapkan_jaringan.py / p2_worker.py. Hanya untuk Windows dengan VISSIM 8 dan pywin32; di luar itu modul ini dipakai
untuk uji kering (uji_kering) dengan objek COM tiruan, agar urutan panggilan dan format rekaman jsonl dapat diperiksa.

Pokok yang harus dijaga (semuanya pernah menjadi sumber galat senyap di paper 1):
  * berkas .sig harus ada di folder jaringan, bila tidak RunContinuous() tidak menjalankan apa pun tanpa galat;
  * folder <jaringan>.results dihapus sebelum LoadNet dan SaveNetAs dipanggil sekali sesudahnya;
  * ToTime evaluasi disetel ke 99999 lebih dahulu sebelum FromTime;
  * Volume(1) pada VehicleInput adalah interval waktu ke-1, bukan nomor lengan;
  * P7 (SleepProb) dikirim sebagai pecahan (persen x 0,01);
  * nomor SimulationRun global per berkas, dicari dengan selisih himpunan sebelum/sesudah RunContinuous;
  * QLen/QLenMax hanya menerima dua subatribut (run, interval), atribut lain tiga (run, interval, kelas).
"""
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET

PROGID = ['Vissim.Vissim-64.800', 'Vissim.Vissim.800', 'Vissim.Vissim-64', 'Vissim.Vissim']
ATRIBUT = dict(P1=('ObsrvdVehs', 1.0), P2=('LookAheadDistMax', 1.0), P3=('LookAheadDistMin', 1.0), P4=('LookBackDistMax', 1.0),
               P5=('LookBackDistMin', 1.0), P6=('SleepDur', 1.0), P7=('SleepProb', 0.01), P8=('W74ax', 1.0), P9=('W74bxAdd', 1.0),
               P10=('W74bxMult', 1.0))
# lengan: (nama pendekat VISSIM, QueueCounter, DelayMeasurement, DataCollection, TravelTime lama, VehicleInput, volume dasar kend/jam)
LENGAN = {'Barat': ('Kapten A. Rivai', 1, 1, 1, 1, 1, 810.0), 'Utara': ('Jend. Sudirman Utara', 2, 2, 6, 2, 2, 727.0),
          'Timur': ('Veteran', 3, 3, 11, 3, 3, 541.0), 'Selatan': ('Jend. Sudirman Selatan', 4, 4, 16, 4, 4, 1780.0)}
# seksi tambahan paper 2: no -> (nama, link awal, pos awal, link akhir, pos akhir, panjang m)
SEKSI = {5: ('Rivai 50 m', 1, 355.651, 3, 7.504428, 50.00), 6: ('Sudirman Utara 50 m', 8, 59.519527, 8, 109.519527, 50.00),
         7: ('Veteran 50 m', 6, 334.871962, 6, 384.871962, 50.00), 8: ('Sudirman Selatan 50 m', 11, 226.498896, 11, 276.498896, 50.00),
         9: ('Rivai penuh', 1, 1.0, 3, 7.504428, 404.65), 10: ('Sudirman Utara penuh', 2, 1.0, 8, 109.519527, 306.83),
         11: ('Veteran penuh', 6, 1.0, 6, 384.871962, 383.87), 12: ('Sudirman Selatan penuh', 11, 1.0, 11, 276.498896, 275.50)}
PERIODE_S, PEMANASAN_S, INTERVAL = 3600, 900, 1


def siapkan_jaringan(inpx_asal, keluaran, nama='charitas_p2.inpx'):
    """Salin jaringan paper 1 dan tambahkan seksi waktu tempuh/tundaan 5-12 (berkas asal tidak disentuh)."""
    os.makedirs(keluaran, exist_ok=True); dst = os.path.join(keluaran, nama)
    if os.path.exists(dst):
        return dst
    txt = open(inpx_asal, encoding='utf-8').read()
    tt = ''.join(f'\t\t<vehicleTravelTimeMeasurement name="{n}" no="{k}">\n\t\t\t<end link="{el}" pos="{ep:.6f}"/>\n'
                 f'\t\t\t<start link="{sl}" pos="{sp:.6f}"/>\n\t\t</vehicleTravelTimeMeasurement>\n'
                 for k, (n, sl, sp, el, ep, _) in SEKSI.items())
    dm = ''.join(f'\t\t<delayMeasurement name="{n}" no="{k}">\n\t\t\t<vehTravTmMeas>\n\t\t\t\t<intObjectRef key="{k}"/>\n'
                 f'\t\t\t</vehTravTmMeas>\n\t\t</delayMeasurement>\n' for k, (n, *_r) in SEKSI.items())
    txt = txt.replace('</vehicleTravelTimeMeasurements>', tt + '\t</vehicleTravelTimeMeasurements>', 1)
    txt = txt.replace('</delayMeasurements>', dm + '\t</delayMeasurements>', 1)
    open(dst, 'w', encoding='utf-8').write(txt); ET.parse(dst)                       # validasi XML
    asal = os.path.dirname(inpx_asal)
    for f in os.listdir(asal):
        if f.endswith(('.layx', '.sig')):
            shutil.copy2(os.path.join(asal, f), os.path.join(keluaran, nama.replace('.inpx', '.layx') if f.endswith('.layx') else f))
    return dst


def cek_berkas_sig(inpx):
    xml = open(inpx, encoding='utf-8', errors='ignore').read()
    hilang = [m for m in re.findall(r'supplyFile\d="#data#([^"]+\.sig)"', xml) if not os.path.exists(os.path.join(os.path.dirname(inpx), m))]
    if hilang:
        raise FileNotFoundError(f'berkas .sig tidak ada di folder jaringan: {hilang}')


def buka_vissim(inpx, rand_seed=42, com=None):
    """Buka VISSIM, muat jaringan, setel evaluasi dan simulasi. com: objek tiruan untuk uji kering."""
    if com is None:
        import win32com.client as w
        for pid in PROGID:
            try:
                com = w.Dispatch(pid); break
            except Exception:
                continue
        cek_berkas_sig(inpx)
        hasil = os.path.splitext(inpx)[0] + '.results'
        if os.path.isdir(hasil):
            shutil.rmtree(hasil)
    v = com; v.SuspendUpdateGUI(); v.LoadNet(inpx, False); v.SaveNetAs(inpx)
    lay = inpx.replace('.inpx', '.layx')
    if os.path.exists(lay):
        v.LoadLayout(lay)
    ev = v.Evaluation
    for k in ('QueuesCollectData', 'DelaysCollectData', 'DataCollCollectData', 'VehTravTmsCollectData'):
        ev.SetAttValue(k, True)
    for p in ('Queues', 'Delays', 'DataColl', 'VehTravTms'):
        ev.SetAttValue(f'{p}ToTime', 99999); ev.SetAttValue(f'{p}FromTime', PEMANASAN_S)
        ev.SetAttValue(f'{p}ToTime', PERIODE_S); ev.SetAttValue(f'{p}Interval', PERIODE_S - PEMANASAN_S)
    s = v.Simulation
    for k, val in (('SimPeriod', PERIODE_S), ('NumRuns', 1), ('RandSeed', rand_seed), ('RandSeedIncr', 1), ('UseMaxSimSpeed', True)):
        s.SetAttValue(k, val)
    return v


def terapkan_parameter(v, theta):
    """theta: dict P1..P10 dalam satuan naskah; diterapkan ke semua DrivingBehavior."""
    for b in v.Net.DrivingBehaviors.GetAll():
        for p, x in theta.items():
            attr, skala = ATRIBUT[p]; b.SetAttValue(attr, float(x) * skala)


def terapkan_permintaan(v, skala):
    """skala: dict lengan -> faktor pengali volume dasar (volume_scale_1..4)."""
    no_ke_lengan = {d[5]: (a, d[6]) for a, d in LENGAN.items()}
    for vi in v.Net.VehicleInputs.GetAll():
        a, dasar = no_ke_lengan[int(vi.AttValue('No'))]
        vi.SetAttValue('Volume(1)', dasar * skala[a])


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def jalankan_titik(v, baris, benih=None):
    """Satu run untuk satu baris desain (dict berisi run_id, P1..P10, volume_scale_1..4); hasil rekaman jsonl."""
    t0 = time.time()
    if benih is not None:
        v.Simulation.SetAttValue('RandSeed', int(benih))
    terapkan_parameter(v, {p: baris[p] for p in ATRIBUT})
    terapkan_permintaan(v, {a: baris[f'volume_scale_{i + 1}'] for i, a in enumerate(LENGAN)})
    sebelum = {int(r.AttValue('No')) for r in v.Net.SimulationRuns.GetAll()}
    v.Simulation.RunContinuous()
    baru = sorted({int(r.AttValue('No')) for r in v.Net.SimulationRuns.GetAll()} - sebelum)
    if len(baru) != 1:
        raise RuntimeError(f'diharapkan 1 SimulationRun baru, ditemukan {baru}')
    n = baru[0]; mop = []
    for a, (nama, qc, dmn, dc, ttn, _vi, _b) in LENGAN.items():
        vol = _f(v.Net.DataCollectionMeasurements.ItemByKey(dc).AttValue(f'Vehs({n},{INTERVAL},All)'))
        if not vol:
            raise RuntimeError(f'volume {a} nol: simulasi kemungkinan gagal senyap')
        mop.append(dict(approach=nama, run=1, sim_run_no=n,
                        queue_len=_f(v.Net.QueueCounters.ItemByKey(qc).AttValue(f'QLen({n},{INTERVAL})')),
                        queue_len_max=_f(v.Net.QueueCounters.ItemByKey(qc).AttValue(f'QLenMax({n},{INTERVAL})')),
                        delay=_f(v.Net.DelayMeasurements.ItemByKey(dmn).AttValue(f'VehDelay({n},{INTERVAL},All)')),
                        volume=vol * 3600.0 / (PERIODE_S - PEMANASAN_S),
                        travel_time=_f(v.Net.VehicleTravelTimeMeasurements.ItemByKey(ttn).AttValue(f'TravTm({n},{INTERVAL},All)'))))
    ekstra = {}
    for k in SEKSI:
        tt, dm = v.Net.VehicleTravelTimeMeasurements.ItemByKey(k), v.Net.DelayMeasurements.ItemByKey(k)
        ekstra[f'tt{k}_s'] = _f(tt.AttValue(f'TravTm({n},{INTERVAL},All)')); ekstra[f'tt{k}_kend'] = _f(tt.AttValue(f'Vehs({n},{INTERVAL},All)'))
        ekstra[f'dm{k}_s'] = _f(dm.AttValue(f'VehDelay({n},{INTERVAL},All)'))
    rek = dict(run_id=baris['run_id'], durasi_s=round(time.time() - t0, 1), waktu_selesai=time.time(), desain=dict(baris), mop=mop, ekstra=ekstra)
    if benih is not None:
        rek.update(benih_diminta=int(benih), benih_dipakai=_f(v.Simulation.AttValue('RandSeed')), medan_benih=['rand_seed'])
    return rek


class _Obj:
    """Objek COM tiruan: menyimpan SetAttValue dan mengembalikan nilai sintetis untuk AttValue."""
    def __init__(self, no=1, log=None):
        self.no, self.att, self.log = no, {'No': no}, log if log is not None else []

    def SetAttValue(self, k, v):
        self.att[k] = v; self.log.append(('set', self.no, k, v))

    def AttValue(self, k):
        if k in self.att:
            return self.att[k]
        return 100.0 + self.no if k.startswith('Vehs') else 10.0 + self.no


class _Koleksi:
    def __init__(self, nos, log):
        self.items = {n: _Obj(n, log) for n in nos}

    def GetAll(self):
        return list(self.items.values())

    def ItemByKey(self, k):
        return self.items[k]


class VissimTiruan:
    """Pengganti VISSIM untuk uji kering: mencatat urutan panggilan, menambah satu SimulationRun per RunContinuous."""
    def __init__(self):
        self.log = []; L = self.log
        self.Evaluation, self.Simulation = _Obj(0, L), _Obj(0, L)
        self.Simulation.RunContinuous = self._run
        class Net: pass
        self.Net = Net()
        self.Net.DrivingBehaviors = _Koleksi([1, 2, 3], L); self.Net.VehicleInputs = _Koleksi([1, 2, 3, 4], L)
        self.Net.SimulationRuns = _Koleksi([], L); self.Net.QueueCounters = _Koleksi([1, 2, 3, 4], L)
        self.Net.DelayMeasurements = _Koleksi(range(1, 13), L); self.Net.DataCollectionMeasurements = _Koleksi([1, 6, 11, 16], L)
        self.Net.VehicleTravelTimeMeasurements = _Koleksi(range(1, 13), L)

    def _run(self):
        n = len(self.Net.SimulationRuns.items) + 1; self.Net.SimulationRuns.items[n] = _Obj(n, self.log); self.log.append(('run', n))

    def __getattr__(self, nama):            # SuspendUpdateGUI, LoadNet, SaveNetAs, LoadLayout, Exit
        return lambda *a: self.log.append((nama, *a))


def uji_kering(baris):
    """Jalankan satu titik pada VissimTiruan; hasil (rekaman, log panggilan) untuk diperiksa tanpa VISSIM."""
    v = buka_vissim('jaringan_tiruan.inpx', com=VissimTiruan())
    rek = jalankan_titik(v, baris, benih=43)
    return rek, v.log
