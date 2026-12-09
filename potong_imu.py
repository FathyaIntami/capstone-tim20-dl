
from pathlib import Path

import numpy as np
import pandas as pd


FOLDER = Path.home() / "Downloads" / "dataset imu ponsel"

FILE_ACC = FOLDER / "Accelerometer.csv"
FILE_GYR = FOLDER / "Gyroscope.csv"

ROOT = Path(__file__).resolve().parent
FILE_LABEL = ROOT / "data" / "label.csv"
OUTPUT = ROOT / "data" / "imu_ponsel_windows.npz"

DURASI_TARGET = 720.0
FREKUENSI = 100
DURASI_GESTUR = 3.0
BUANG_AWAL_GESTUR = 1.0

KANAL = ["ax", "ay", "az", "gx", "gy", "gz"]


def baca_sensor(path, nama_kanal):
    df = pd.read_csv(path, sep=";", decimal=",")

    waktu = pd.to_numeric(
        df.iloc[:, 0], errors="coerce"
    ).to_numpy()

    nilai = df.iloc[:, 1:4].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)

    valid = np.isfinite(waktu) & np.isfinite(nilai).all(axis=1)
    waktu = waktu[valid]
    nilai = nilai[valid]

    if len(waktu) == 0:
        raise ValueError(f"Tidak ada data sensor valid: {path}")

    urutan = np.argsort(waktu, kind="stable")
    waktu = waktu[urutan]
    nilai = nilai[urutan]

    waktu_unik, inverse = np.unique(waktu, return_inverse=True)
    jumlah = np.bincount(inverse)

    nilai_gabung = np.zeros((len(waktu_unik), 3))
    np.add.at(nilai_gabung, inverse, nilai)
    nilai_gabung /= jumlah[:, None]

    return waktu_unik, nilai_gabung


def potong_jendela(
    sinyal,
    label,
    durasi_gestur=DURASI_GESTUR,
    frekuensi=FREKUENSI,
    buang_awal=BUANG_AWAL_GESTUR,
    panjang_jendela=200,
):
    if len(label) != 240:
        raise ValueError(f"Jumlah label bukan 240: {len(label)}")

    sampel_per_gestur = int(durasi_gestur * frekuensi)
    indeks_awal = int(buang_awal * frekuensi)

    X = []
    y = []
    partisipan = []

    for i, baris in label.iterrows():
        awal = i * sampel_per_gestur + indeks_awal
        akhir = awal + panjang_jendela

        jendela = sinyal[awal:akhir]

        if jendela.shape != (panjang_jendela, 6):
            raise ValueError(f"Jendela gestur {i} tidak lengkap.")

        X.append(jendela)
        y.append(str(baris["gestur"]).strip().lower())
        partisipan.append(
            str(baris["partisipan"]).strip().upper()
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    partisipan = np.asarray(partisipan)

    if not np.isfinite(X).all():
        raise ValueError("Data mengandung NaN atau Inf.")

    return X, y, partisipan


def buat_dataset(file_acc, file_gyr, file_label):
    t_acc, acc = baca_sensor(file_acc, ["ax", "ay", "az"])
    t_gyr, gyr = baca_sensor(file_gyr, ["gx", "gy", "gz"])

    waktu_mulai = max(t_acc[0], t_gyr[0])
    waktu_akhir = min(t_acc[-1], t_gyr[-1])

    waktu_selesai = waktu_mulai + DURASI_TARGET

    if waktu_akhir < waktu_selesai:
        raise ValueError("Rekaman sensor tidak mencukupi 720 detik.")

    jumlah_sampel = int(DURASI_TARGET * FREKUENSI)

    waktu_target = (
        waktu_mulai
        + np.arange(jumlah_sampel) / FREKUENSI
    )

    acc_target = np.column_stack([
        np.interp(waktu_target, t_acc, acc[:, i])
        for i in range(3)
    ])

    gyr_target = np.column_stack([
        np.interp(waktu_target, t_gyr, gyr[:, i])
        for i in range(3)
    ])

    sinyal = np.column_stack(
        [acc_target, gyr_target]
    ).astype(np.float32)

    label = pd.read_csv(file_label)

    X, y, partisipan = potong_jendela(sinyal, label)

    return X, y, partisipan, waktu_mulai, waktu_selesai, waktu_akhir


def main():
    X, y, partisipan, waktu_mulai, waktu_selesai, waktu_akhir = (
        buat_dataset(FILE_ACC, FILE_GYR, FILE_LABEL)
    )

    np.savez_compressed(
        OUTPUT,
        X=X,
        y=y,
        partisipan=partisipan,
    )

    print("BERHASIL")
    print(f"Rentang waktu: {waktu_mulai:.3f} - {waktu_selesai:.3f}")
    print(f"Durasi dipakai: {DURASI_TARGET:.2f} detik")
    print(
        "Durasi dibuang di belakang: "
        f"{waktu_akhir - waktu_selesai:.3f} detik"
    )
    print(f"Data: {X.shape}")
    print(f"Jumlah gestur: {len(X)}")
    print(f"Partisipan: {np.unique(partisipan)}")
    print(f"File: {OUTPUT}")


if __name__ == "__main__":
    main()
