# -*- coding: utf-8 -*-
"""MANIFEST.csv for this repository: every file with its size, SHA-256, stage and step of the research flow diagram.

Usage (from the repository root): python jalankan/00_manifest.py [output, default MANIFEST.csv]
Stage and step are read from the folder names: data/tahapN/lXX_..., data/tahapN/B..., vissim/<stage>_<step>_...
"""
import csv, hashlib, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {'.git', '__pycache__', '.cache'}
ROMAN = {'1': 'I', '2': 'II', '3': 'III', '4': 'IV'}


def langkah(folder):
    """'l08_l09_surrogate' -> '8-9'; 'B3_B4_kurva' -> 'B3-B4'; anything else -> folder name."""
    l = re.findall(r'(?:^|_)l(\d{2})(?=_|$)', folder)
    if l:
        return '-'.join(str(int(x)) for x in l)
    b = re.findall(r'(?:^|_)(B\d)(?=_|$)', folder)
    if b:
        return '-'.join(b)
    return folder


def klasifikasi(rel):
    parts = rel.split('/')
    if parts[0] == 'data' and len(parts) > 2 and parts[1].startswith('tahap'):
        return 'data', ROMAN.get(parts[1][5:], parts[1]), langkah(parts[2]) if len(parts) > 3 else ''
    if parts[0] == 'vissim' and len(parts) > 2:
        m = re.match(r'(I{1,3}|IV)_(.*)', parts[1])
        if m:
            return 'vissim', m.group(1), langkah(m.group(2))
        return 'vissim', '', ''
    if parts[0] == 'hasil':
        st = next((ROMAN[p[5:]] for p in parts if p.startswith('tahap') and p[5:] in ROMAN), '')
        return 'hasil', st, ''
    if parts[0] in ('ndd', 'jalankan'):
        st = next((ROMAN[p[5]] for p in parts if re.match(r'tahap\d', p) and p[5] in ROMAN), '')
        return 'kode', st, ''
    return 'dokumentasi', '', ''


def main(out='MANIFEST.csv'):
    rows = []
    for d, ds, fs in os.walk(ROOT):
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
        for f in sorted(fs):
            if f.endswith('.pyc'):
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, ROOT).replace(os.sep, '/')
            if rel == out:
                continue
            h = hashlib.sha256()
            with open(p, 'rb') as fh:
                for blok in iter(lambda: fh.read(1 << 20), b''):
                    h.update(blok)
            kat, st, lk = klasifikasi(rel)
            rows.append([rel, kat, st, lk, os.path.getsize(p), h.hexdigest()])
    with open(os.path.join(ROOT, out), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['jalur', 'kategori', 'tahap', 'langkah', 'ukuran_byte', 'sha256'])
        w.writerows(rows)
    print(f'{out}: {len(rows)} berkas')


if __name__ == '__main__':
    main(*sys.argv[1:])
