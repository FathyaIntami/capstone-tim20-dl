"""Pra-pemrosesan rekaman IMU ponsel phyphox (8 Des 2026) ke format 100 Hz 6-kanal.

Menggabungkan `Accelerometer.csv` dan `Gyroscope.csv` dari arsip phyphox menjadi
satu berkas seragam 100 Hz (`data/imu_ponsel_20261208.csv`) siap potong jendela 200x6,
serta menghasilkan ringkasan mutu sinyal `I1` dan uji inferensi tanpa label.

Catatan integritas: berkas ini TIDAK membuat label palsu; evaluasi berlabel tetap
menunggu `label.csv` yang sejajar dengan rentang waktu 2026-12-08 10:50-11:04 WIB.

    python models/123450022/proses_imu_ponsel.py [path_ke_zip_phyphox]
"""
from __future__ import annotations

import csv
import json
import sys
import zipfile
from io import TextIOWrapper
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))


def _baca_csv_dari_zip(zf: zipfile.ZipFile, nama: str) -> tuple[list[str], list[list[str]]]:
    raw = zf.open(nama)
    wrapper = TextIOWrapper(raw, encoding="utf-8-sig")
    sampel = wrapper.read(4096)
    wrapper.seek(0)
    delim = ";" if sampel.count(";") > sampel.count(",") else ","
    reader = csv.reader(wrapper, delimiter=delim)
    rows = list(reader)
    return rows[0], rows[1:]


def _ke_float(teks: str) -> float:
    return float(teks.strip().replace(",", "."))


def proses_zip_phyphox(zip_path: Path, out_csv: Path) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        _, acc_rows = _baca_csv_dari_zip(zf, "Accelerometer.csv")
        _, gyr_rows = _baca_csv_dari_zip(zf, "Gyroscope.csv")
        _, time_rows = _baca_csv_dari_zip(zf, "meta/time.csv")
        _, dev_rows = _baca_csv_dari_zip(zf, "meta/device.csv")

    acc = np.array([[_ke_float(x) for x in r[:4]] for r in acc_rows], dtype=np.float64)
    gyr = np.array([[_ke_float(x) for x in r[:4]] for r in gyr_rows], dtype=np.float64)

    # Ambil timestamp sistem START (detik epoch)
    t_start_unix = 0.0
    waktu_teks = {}
    for r in time_rows:
        if len(r) >= 4:
            waktu_teks[r[0].strip()] = r[3].strip()
            if r[0].strip() == "START":
                t_start_unix = _ke_float(r[2])

    dev = {r[0].strip(): r[1].strip() for r in dev_rows if len(r) >= 2}

    # Resampling sinkron ke grid seragam 100 Hz (dt = 0.01 s)
    t0 = max(float(acc[0, 0]), float(gyr[0, 0]))
    t1 = min(float(acc[-1, 0]), float(gyr[-1, 0]))
    t_grid = np.arange(t0, t1, 0.01, dtype=np.float64)

    ax, ay, az = [np.interp(t_grid, acc[:, 0], acc[:, c]) for c in (1, 2, 3)]
    gx, gy, gz = [np.interp(t_grid, gyr[:, 0], gyr[:, c]) for c in (1, 2, 3)]
    sinyal = np.column_stack([ax, ay, az, gx, gy, gz]).astype(np.float32)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_rel", "t_unix", "ax", "ay", "az", "gx", "gy", "gz"])
        for i in range(len(t_grid)):
            w.writerow([
                f"{t_grid[i]:.4f}",
                f"{t_start_unix + t_grid[i]:.4f}",
                f"{sinyal[i, 0]:.6f}",
                f"{sinyal[i, 1]:.6f}",
                f"{sinyal[i, 2]:.6f}",
                f"{sinyal[i, 3]:.6f}",
                f"{sinyal[i, 4]:.6f}",
                f"{sinyal[i, 5]:.6f}",
            ])

    # Hitung statistik mutu dan aktivitas gerak (jendela 2 detik = 200 sampel @ 100 Hz)
    dt_acc = np.diff(acc[:, 0])
    dt_gyr = np.diff(gyr[:, 0])
    gyr_norm = np.linalg.norm(sinyal[:, 3:], axis=1)
    n_detik = len(gyr_norm) // 100
    detik_aktif = int((gyr_norm[: n_detik * 100].reshape(n_detik, 100).max(axis=1) > 0.3).sum())

    # Potong menjadi jendela berurutan 200 sampel (2 detik) tanpa tumpang tindih
    n_win = len(sinyal) // 200
    X_win = sinyal[: n_win * 200].reshape(n_win, 200, 6)

    ringkasan = {
        "sumber_zip": zip_path.name,
        "berkas_keluaran": str(out_csv.relative_to(AKAR)),
        "perangkat": f"{dev.get('deviceBrand', '')} {dev.get('deviceModel', '')}".strip(),
        "waktu_mulai": waktu_teks.get("START", ""),
        "waktu_selesai": waktu_teks.get("PAUSE", ""),
        "baris_acc": int(len(acc)),
        "baris_gyr": int(len(gyr)),
        "laju_acc_hz": round(float(1.0 / np.median(dt_acc[dt_acc > 0])), 2),
        "laju_gyr_hz": round(float(1.0 / np.median(dt_gyr[dt_gyr > 0])), 2),
        "baris_100hz": int(len(t_grid)),
        "durasi_detik": round(float(t1 - t0), 2),
        "detik_total": int(n_detik),
        "detik_aktif_gyro_gt_0_3": detik_aktif,
        "jendela_200x6_tersedia": int(n_win),
        "std_acc_xyz": [round(float(x), 3) for x in sinyal[:, :3].std(axis=0)],
        "std_gyr_xyz": [round(float(x), 3) for x in sinyal[:, 3:].std(axis=0)],
        "status_label": "belum_ada_label_csv_20261208",
    }
    return ringkasan, X_win


def main() -> None:
    default_zip = Path(
        "/Users/vanysalsabilaputri/.gemini/antigravity/brain/a4447d71-2723-4cd6-80fc-fdd074f0695d/.user_uploaded/media_1796818281223_1f21bf1f.zip"
    )
    zip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_zip
    out_csv = AKAR / "data" / "imu_ponsel_20261208.csv"
    meta_json = AKAR / "models" / "123450022" / "imu_ponsel_ringkasan.json"

    ringkasan, X_win = proses_zip_phyphox(zip_path, out_csv)
    meta_json.write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== PRA-PEMROSESAN IMU PONSEL PHYPHOX (I1) ===")
    for k, v in ringkasan.items():
        print(f"  {k}: {v}")
    print(f"  Bentuk tensor jendela siap uji: {X_win.shape} (float32)")


if __name__ == "__main__":
    main()
