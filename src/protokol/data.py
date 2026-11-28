
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

TUGAS = "klasifikasi"

KANAL = 6
PANJANG_JENDELA = 200
JUMLAH_PARTISIPAN = 6
JUMLAH_GESTUR = 8
ULANGAN = 5
SEED = 2026

AMBANG_DURASI = 1.99
AMBANG_GAP = 0.030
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


def _baca_data():
    root = Path(__file__).resolve().parents[2]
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
        [
            [float(r[k]) for k in KANAL_IMU]
            for r in baris_imu
        ],
        dtype=np.float64,
    )

    # Urutkan waktu dan gabungkan timestamp duplikat
    urutan = np.argsort(waktu, kind="stable")
    waktu = waktu[urutan]
    sinyal = sinyal[urutan]

    waktu_unik, inverse = np.unique(
        waktu,
        return_inverse=True,
    )

    jumlah = np.bincount(inverse)
    sinyal_gabung = np.zeros(
        (len(waktu_unik), KANAL),
        dtype=np.float64,
    )

    np.add.at(sinyal_gabung, inverse, sinyal)
    sinyal_gabung /= jumlah[:, None]

    return waktu_unik, sinyal_gabung, baris_label


def muat():
    """
    Memuat data ESP32 untuk pengujian sementara pipeline.

    Kondisi:
    - Membuang satu detik pertama.
    - Durasi minimal 1,99 detik.
    - Gap maksimum 30 ms.
    - Resampling menjadi 200 sampel pada 100 Hz.
    - Normalisasi menggunakan data train saja.

    Pembagian sementara:
    - Train: P01-P04
    - Validasi: P05
    - Test: P06

    CATATAN:
    Data berasal dari ESP32 stasioner, bukan IMU ponsel peserta.
    Hasilnya hanya untuk pengujian pipeline, bukan evaluasi final.
    """

    waktu, sinyal, baris_label = _baca_data()

    X = []
    y = []
    partisipan = []

    langkah = 1.0 / FREKUENSI_TARGET
    offset = np.arange(PANJANG_JENDELA) * langkah

    for r in baris_label:
        nama_gestur = r["gestur"].strip().lower()
        nama_partisipan = r["partisipan"].strip().upper()

        if nama_gestur not in LABEL_GESTUR:
            continue

        mulai = float(r["t_mulai_host"]) + 1.0
        selesai = float(r["t_selesai_host"])

        kiri = np.searchsorted(waktu, mulai, side="left")
        kanan = np.searchsorted(waktu, selesai, side="right")

        waktu_kondisi = waktu[kiri:kanan]
        sinyal_kondisi = sinyal[kiri:kanan]

        if len(waktu_kondisi) < 2:
            continue

        durasi = waktu_kondisi[-1] - waktu_kondisi[0]
        gap_maks = np.max(np.diff(waktu_kondisi))

        if durasi < AMBANG_DURASI:
            continue

        if gap_maks > AMBANG_GAP:
            continue

        # Grid 200 sampel dengan interval 10 ms
        waktu_target = waktu_kondisi[0] + offset

        if waktu_target[-1] > waktu_kondisi[-1] + 1e-9:
            continue

        jendela = np.column_stack([
            np.interp(
                waktu_target,
                waktu_kondisi,
                sinyal_kondisi[:, kanal],
            )
            for kanal in range(KANAL)
        ])

        X.append(jendela)
        y.append(LABEL_GESTUR[nama_gestur])
        partisipan.append(nama_partisipan)

    if not X:
        raise ValueError(
            "Tidak ada kondisi yang memenuhi kriteria kualitas data."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    partisipan = np.asarray(partisipan)

    # Split berdasarkan partisipan
    mask_train = np.isin(
        partisipan, ["P01", "P02", "P03", "P04"]
    )
    mask_val = partisipan == "P05"
    mask_test = partisipan == "P06"

    X_train, y_train = X[mask_train], y[mask_train]
    X_val, y_val = X[mask_val], y[mask_val]
    X_test, y_test = X[mask_test], y[mask_test]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError(
            "Train, validasi, atau test kosong. Periksa data partisipan."
        )

    if not set(np.unique(y_val)).issubset(set(np.unique(y_train))):
        raise ValueError(
            "Ada kelas validasi yang tidak ditemukan pada data train."
        )

    if not set(np.unique(y_test)).issubset(set(np.unique(y_train))):
        raise ValueError(
            "Ada kelas test yang tidak ditemukan pada data train."
        )

    # Normalisasi hanya berdasarkan data train
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    print("DATA ESP32 - EKSPERIMEN SEMENTARA")
    print(f"Total kondisi lolos: {len(X)}")
    print(f"Train: {len(X_train)}")
    print(f"Validasi: {len(X_val)}")
    print(f"Test: {len(X_test)}")

    return (
        X_train.astype(np.float32),
        y_train.astype(np.int64),
        X_val.astype(np.float32),
        y_val.astype(np.int64),
        X_test.astype(np.float32),
        y_test.astype(np.int64),
    )
