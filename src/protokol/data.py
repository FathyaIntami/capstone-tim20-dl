from __future__ import annotations

import numpy as np

TUGAS = "klasifikasi"

KANAL = 6
PANJANG_JENDELA = 200
JUMLAH_PARTISIPAN = 6
JUMLAH_GESTUR = 8
ULANGAN = 5
SEED = 2026


def muat():
    """
    Membuat data IMU sintetis untuk pengujian pipeline.

    Bentuk X: (jumlah_jendela, 200, 6)
    Label y: 8 kelas gestur.

    Pembagian kelompok:
    - Train: P01-P04
    - Validasi: P05
    - Test: P06

    CATATAN:
    Data ini sintetis, bukan data eksperimen IMU ponsel.
    """

    rng = np.random.default_rng(SEED)

    jumlah = JUMLAH_PARTISIPAN * JUMLAH_GESTUR * ULANGAN

    X = np.zeros(
        (jumlah, PANJANG_JENDELA, KANAL),
        dtype=np.float32
    )
    y = np.zeros(jumlah, dtype=np.int64)
    partisipan = np.zeros(jumlah, dtype=np.int64)

    indeks = 0

    for p in range(JUMLAH_PARTISIPAN):
        for gestur in range(JUMLAH_GESTUR):
            for _ in range(ULANGAN):
                t = np.linspace(0, 2 * np.pi, PANJANG_JENDELA)
                sinyal = np.zeros((PANJANG_JENDELA, KANAL))

                for kanal in range(KANAL):
                    frekuensi = gestur + 1
                    amplitudo = 0.5 + 0.1 * kanal

                    sinyal[:, kanal] = (
                        amplitudo * np.sin(
                            frekuensi * t + kanal
                        )
                    )

                noise = rng.normal(
                    0,
                    0.1,
                    size=(PANJANG_JENDELA, KANAL)
                )

                X[indeks] = sinyal + noise
                y[indeks] = gestur
                partisipan[indeks] = p

                indeks += 1

    # Split berdasarkan partisipan, bukan jendela.
    mask_train = partisipan < 4
    mask_val = partisipan == 4
    mask_test = partisipan == 5

    X_train = X[mask_train]
    y_train = y[mask_train]

    X_val = X[mask_val]
    y_val = y[mask_val]

    X_test = X[mask_test]
    y_test = y[mask_test]

    # Normalisasi dihitung dari data train saja.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return (
        X_train.astype(np.float32),
        y_train.astype(np.int64),
        X_val.astype(np.float32),
        y_val.astype(np.int64),
        X_test.astype(np.float32),
        y_test.astype(np.int64),
    )
