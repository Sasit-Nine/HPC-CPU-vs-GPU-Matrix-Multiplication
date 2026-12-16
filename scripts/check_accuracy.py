#!/usr/bin/env python3
"""ตรวจความถูกต้องของผลคูณเมทริกซ์ CPU/GPU ในโฟลเดอร์ outputs

ใช้ผล CPU เป็น Reference แล้วเทียบ GPU ทุกไฟล์ (Max Abs Error, RMSE, จำนวนค่าที่ไม่ตรง)
และตรวจซ้ำว่าผล CPU ถูกจริงโดยคำนวณ A x B ใหม่จาก datasets/dataset_<N>.bin ด้วย numpy (int64)

usage: python scripts/check_accuracy.py [project_dir] [--csv outputs/accuracy.csv]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

HEADER_SIZE = re.compile(r'^Matrix Size:\s*(\d+)x(\d+)\s*$')
HEADER_TIME = re.compile(r'^Time\s*:\s*([-+0-9.eE]+)\s*ms\s*$')
GPU_NAME = re.compile(r'gpu_result_(\d+)_threads_(\d+)\.txt$')


class FormatError(Exception):
    pass


def load_result(path: Path, n_expected: int):
    with path.open() as f:
        lines = f.read().splitlines()
    if len(lines) < 2:
        raise FormatError('ไฟล์สั้นเกินไป')
    m = HEADER_SIZE.match(lines[0])
    if not m or int(m.group(1)) != n_expected or int(m.group(2)) != n_expected:
        raise FormatError(f'header ขนาดไม่ตรง: {lines[0]!r}')
    t = HEADER_TIME.match(lines[1])
    if not t:
        raise FormatError(f'header เวลาไม่ถูกต้อง: {lines[1]!r}')
    rows = [ln.split() for ln in lines[2:] if ln.strip()]
    if len(rows) != n_expected:
        raise FormatError(f'จำนวนแถว {len(rows)} ไม่เท่ากับ {n_expected}')
    bad = [i for i, r in enumerate(rows) if len(r) != n_expected]
    if bad:
        raise FormatError(f'แถว {bad[:5]} มีจำนวนคอลัมน์ไม่เท่ากับ {n_expected}')
    return float(t.group(1)), np.array(rows, dtype=np.int64)


def load_dataset(path: Path):
    raw = np.fromfile(path, dtype='<i4')
    n = int(raw[0])
    if raw.size != 1 + 2 * n * n:
        raise FormatError(f'{path.name}: ขนาดไฟล์ไม่ตรงกับ N={n}')
    a = raw[1:1 + n * n].reshape(n, n).astype(np.int64)
    b = raw[1 + n * n:].reshape(n, n).astype(np.int64)
    return n, a, b


def compare(ref: np.ndarray, got: np.ndarray):
    diff = (ref - got).astype(np.float64)
    absd = np.abs(diff)
    mism = int(np.count_nonzero(absd))
    first = None
    if mism:
        r, c = np.argwhere(absd > 0)[0]
        first = f'C[{r},{c}] ref={ref[r, c]} got={got[r, c]}'
    return float(absd.max()), float(np.sqrt(np.mean(diff ** 2))), mism, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project_dir', nargs='?', default=Path(__file__).resolve().parent.parent, type=Path)
    ap.add_argument('--csv', type=Path, default=None)
    args = ap.parse_args()

    root = args.project_dir
    out_dir, ds_dir = root / 'outputs', root / 'datasets'
    rows_out = []
    problems = 0

    for cpu_file in sorted(out_dir.glob('cpu_result_*.txt'), key=lambda p: int(re.findall(r'\d+', p.name)[0])):
        n = int(re.findall(r'\d+', cpu_file.name)[0])
        print(f'\n=== N = {n} ===')
        try:
            cpu_time, cpu = load_result(cpu_file, n)
        except FormatError as e:
            print(f'  [FAIL] {cpu_file.name}: {e}')
            problems += 1
            continue

        ds_file = ds_dir / f'dataset_{n}.bin'
        if ds_file.exists():
            dn, a, b = load_dataset(ds_file)
            true_c = a @ b
            overflow = bool(np.abs(true_c).max() > np.iinfo(np.int32).max)
            mx, rmse, mism, first = compare(true_c, cpu)
            status = 'PASS' if mism == 0 and not overflow else 'FAIL'
            problems += status == 'FAIL'
            print(f'  [{status}] CPU vs numpy (A x B จาก dataset): max_abs={mx:g} rmse={rmse:g} mismatch={mism}'
                  f'{" overflow int32!" if overflow else ""}{" first " + first if first else ""}')
        else:
            print(f'  [SKIP] ไม่พบ {ds_file.name} จึงตรวจผล CPU กับ dataset ไม่ได้')

        gpu_files = sorted(out_dir.glob(f'gpu_result_{n}_threads_*.txt'),
                           key=lambda p: int(GPU_NAME.search(p.name).group(2)))
        for gf in gpu_files:
            th = int(GPU_NAME.search(gf.name).group(2))
            try:
                t, gpu = load_result(gf, n)
            except FormatError as e:
                print(f'  [FAIL] {gf.name}: {e}')
                problems += 1
                continue
            mx, rmse, mism, first = compare(cpu, gpu)
            ok = mism == 0
            notes = []
            if t <= 0:
                notes.append('เวลา = 0 ms ใช้ไม่ได้')
            if not np.any(gpu):
                notes.append('เมทริกซ์เป็น 0 ทั้งหมด (kernel อาจไม่ทำงาน)')
                ok = False
            problems += not ok
            print(f'  [{"PASS" if ok else "FAIL"}] threads={th:>4}  time={t:>10.4f} ms  max_abs={mx:g}  '
                  f'rmse={rmse:g}  mismatch={mism}/{n * n}'
                  + (f'  first {first}' if first else '') + (f'  ({"; ".join(notes)})' if notes else ''))
            rows_out.append(dict(N=n, threads=th, time_ms=t, max_abs_error=mx, rmse=rmse,
                                 mismatches=mism, total=n * n, result='PASS' if ok else 'FAIL',
                                 note='; '.join(notes)))

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
        print(f'\nบันทึก CSV: {args.csv}')

    print(f'\nสรุป: ตรวจ GPU {len(rows_out)} ไฟล์, พบปัญหา {problems} รายการ')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
