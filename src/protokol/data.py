
from __future__ import annotations

from pathlib import Path

import numpy as np

TUGAS = "klasifikasi"

KANAL = 6
PANJANG_JENDELA = 200
JUMLAH_PARTISIPAN = 6
JUMLAH_GESTUR = 8
ULANGAN = 5
SEED = 2026

FREKUENSI_TARGET = 100
KANAL_IMU = ["ax", "ay", "az", "gx", "gy", "gz"]

DAFTAR_GESTUR = [
    "dorong ke depan",
    "geser ke kanan",
    "geser ke kiri",
    "ketuk udara dua kali",
    "lambaian",
    "putar berlawanan arah",
    "putar searah jarum jam",
    "tarik ke bawah",
]

LABEL_GESTUR = {
    nama: indeks for indeks, nama in enumerate(DAFTAR_GESTUR)
}


def _root():
    return Path(__file__).resolve().parents[2]


def _bagi_dan_normalisasi(X, y, partisipan):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    partisipan = np.asarray(partisipan)

    if X.ndim != 3 or X.shape[1:] != (PANJANG_JENDELA, KANAL):
        raise ValueError(f"Shape data tidak sesuai: {X.shape}")

    if len(y) != len(X) or len(partisipan) != len(X):
        raise ValueError("Jumlah data, label, dan partisipan tidak sama.")

    if not np.isfinite(X).all():
        raise ValueError("Data mengandung NaN atau Inf.")

    mask_train = np.isin(
        partisipan, ["P01", "P02", "P03", "P04"]
    )
    mask_val = partisipan == "P05"
    mask_test = partisipan == "P06"

    X_train, y_train = X[mask_train], y[mask_train]
    X_val, y_val = X[mask_val], y[mask_val]
    X_test, y_test = X[mask_test], y[mask_test]

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError("Train, validasi, atau test kosong.")

    if not set(np.unique(y_val)).issubset(set(np.unique(y_train))):
        raise ValueError("Kelas validasi tidak seluruhnya ada di train.")

    if not set(np.unique(y_test)).issubset(set(np.unique(y_train))):
        raise ValueError("Kelas test tidak seluruhnya ada di train.")

    # Statistik normalisasi hanya dipelajari dari data train.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print("DATA IMU PONSEL")
    print(f"Total kondisi: {len(X)}")
    print(f"Train: {len(X_train)}")
    print(f"Validasi: {len(X_val)}")
    print(f"Test: {len(X_test)}")
    print("Split partisipan: P01-P04 / P05 / P06")
    print("Normalisasi: train-only")

    return (
        X_train.astype(np.float32),
        y_train.astype(np.int64),
        X_val.astype(np.float32),
        y_val.astype(np.int64),
        X_test.astype(np.float32),
        y_test.astype(np.int64),
    )


def muat():
    """Memuat window IMU ponsel yang sudah disiapkan."""

    file_data = _root() / "data" / "imu_ponsel_windows.npz"

    if not file_data.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {file_data}"
        )

    with np.load(file_data, allow_pickle=False) as data:
        X = data["X"]
        label_teks = data["y"].astype(str)
        partisipan = data["partisipan"].astype(str)

    label_teks = np.char.lower(np.char.strip(label_teks))
    y = []

    for nama in label_teks:
        if nama not in LABEL_GESTUR:
            raise ValueError(f"Label gestur tidak dikenal: {nama}")
        y.append(LABEL_GESTUR[nama])

    y = np.asarray(y, dtype=np.int64)

    print(f"Sumber data: {file_data.name}")
    print(f"Rentang kanal: {KANAL_IMU}")

    return _bagi_dan_normalisasi(X, y, partisipan)


def muat_esp32():
    """Loader ESP32 lama untuk pemeriksaan pipeline, bukan evaluasi utama."""

    import csv

    root = _root()
    file_imu = root / "data" / "imu.csv"
    file_label = root / "data" / "label.csv"

    if not file_imu.exists() or not file_label.exists():
        raise FileNotFoundError(
            "data/imu.csv dan data/label.csv harus tersedia."
        )

    with open(file_imu, newline="", encoding="utf-8-sig") as f:
        baris_imu = list(csv.DictReader(f))

    with open(file_label, newline="", encoding="utf-8-sig") as f:
        baris_label = list(csv.DictReader(f))

    waktu = np.array(
        [float(r["t_host"]) for r in baris_imu],
        dtype=np.float64,
    )
    sinyal = np.array(
        [[float(r[k]) for k in KANAL_IMU] for r in baris_imu],
        dtype=np.float64,
    )

    urutan = np.argsort(waktu, kind="stable")
    waktu, sinyal = waktu[urutan], sinyal[urutan]

    waktu_unik, inverse = np.unique(waktu, return_inverse=True)
    jumlah = np.bincount(inverse)
    sinyal_gabung = np.zeros((len(waktu_unik), KANAL))
    np.add.at(sinyal_gabung, inverse, sinyal)
    sinyal_gabung /= jumlah[:, None]

    X, y, partisipan = [], [], []
    offset = np.arange(PANJANG_JENDELA) / FREKUENSI_TARGET

    for r in baris_label:
        nama = r["gestur"].strip().lower()
        peserta = r["partisipan"].strip().upper()

        if nama not in LABEL_GESTUR:
            continue

        mulai = float(r["t_mulai_host"]) + 1.0
        selesai = float(r["t_selesai_host"])

        kiri = np.searchsorted(waktu_unik, mulai, side="left")
        kanan = np.searchsorted(waktu_unik, selesai, side="right")

        tw = waktu_unik[kiri:kanan]
        sw = sinyal_gabung[kiri:kanan]

        if len(tw) < 2:
            continue
        if tw[-1] - tw[0] < 1.99:
            continue
        if np.max(np.diff(tw)) > 0.030:
            continue

        target = tw[0] + offset
        if target[-1] > tw[-1] + 1e-9:
            continue

        window = np.column_stack([
            np.interp(target, tw, sw[:, k])
            for k in range(KANAL)
        ])

        X.append(window)
        y.append(LABEL_GESTUR[nama])
        partisipan.append(peserta)

    if not X:
        raise ValueError("Tidak ada kondisi ESP32 yang lolos.")

    print("DATA ESP32 - DIAGNOSTIK PIPELINE")
    return _bagi_dan_normalisasi(
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(partisipan),
    )
