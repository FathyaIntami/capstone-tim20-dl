"""Pemuat data kasus tim — MILIK TIM, dibekukan setelah Sprint 0 dengan persetujuan pembimbing.

Kasus : Gestur dinamis dari IMU ponsel (kamera sebagai acuan)
Sumber: data/sesi-20261124-102721/ (session meja, rekaman 24 Nov 2026)

Kontrak yang dipakai penilai dan baseline starter:

    TUGAS = "klasifikasi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

- X: ndarray float32  [N, panjang_jendela, 6]  (ax,ay,az,gx,gy,gz dinormalisasi)
- y: label bulat 0..7 (8 gestur)
- Split per partisipan (leave-one-participant-out) → val = P01, test = P02, train = sisanya
  Ini konsisten di semua laptop karena tidak bergantung pada seed acak.
- Satu detik pertama tiap kondisi dibuang (sesuai instruksi tim pengajar).
- Normalisasi mean/std dari data latih saja (diterapkan ke val & test).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common import manifest

TUGAS = "klasifikasi"

# ── Konfigurasi jendela ────────────────────────────────────────────────────────
FS          = 100          # Hz (nominal IMU)
DETIK_BUANG = 1.0          # satu detik pertama dibuang per kondisi
DURASI      = 2.0          # detik yang dipakai (dari detik ke-1 s.d. ke-3)
PANJANG     = int(DURASI * FS)   # 200 sampel

# ── 8 gestur → label integer ───────────────────────────────────────────────────
GESTUR = [
    "lambaian",
    "putar searah jarum jam",
    "putar berlawanan arah",
    "tarik ke bawah",
    "dorong ke depan",
    "ketuk udara dua kali",
    "geser ke kiri",
    "geser ke kanan",
]
GESTUR2INT: dict[str, int] = {g: i for i, g in enumerate(GESTUR)}

# ── Split per partisipan ───────────────────────────────────────────────────────
# P01 → val, P02 → test, P03‥P06 → train
# Konstan (tidak bergantung seed) agar data_hash konsisten.
_PARTISIPAN_VAL  = {"P01"}
_PARTISIPAN_TEST = {"P02"}


def _iris_imu(imu: pd.DataFrame, baris: pd.Series) -> np.ndarray | None:
    """Potong jendela IMU dari satu kondisi label; buang 1 detik pertama."""
    t_mulai = float(baris["t_mulai_host"])
    t_selesai = float(baris["t_selesai_host"])
    # buang 1 detik pertama
    t_jendela_mulai = t_mulai + DETIK_BUANG
    mask = (imu["t_host"] >= t_jendela_mulai) & (imu["t_host"] < t_selesai)
    potongan = imu.loc[mask, ["ax", "ay", "az", "gx", "gy", "gz"]].values.astype(np.float32)
    if len(potongan) < PANJANG:
        return None   # sampel terlalu pendek — lewati
    # ambil tepat PANJANG sampel dari awal (atau interpolasi sederhana)
    return potongan[:PANJANG]


def _bangun_dataset(sesi_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kembalikan (X, y, partisipan) dari satu folder sesi."""
    _ = manifest.baca()   # pastikan MANIFEST ada (memicu error cepat jika tidak)

    imu = pd.read_csv(sesi_dir / "imu.csv")
    label = pd.read_csv(sesi_dir / "label.csv")

    # urutkan berdasarkan t_host agar pencarian cepat
    imu = imu.sort_values("t_host").reset_index(drop=True)

    Xs, ys, parts = [], [], []
    for _, baris in label.iterrows():
        gestur = baris["gestur"]
        if gestur not in GESTUR2INT:
            continue
        jendela = _iris_imu(imu, baris)
        if jendela is None:
            continue
        Xs.append(jendela)
        ys.append(GESTUR2INT[gestur])
        parts.append(str(baris["partisipan"]))

    X = np.stack(Xs, axis=0)          # [N, 200, 6]
    y = np.array(ys, dtype=np.int64)
    parts = np.array(parts)
    return X, y, parts


def _normalisasi(Xtr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray | None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Standarisasi per-kanal dari data latih saja."""
    mu = Xtr.mean(axis=(0, 1), keepdims=True)   # [1, 1, 6]
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xva = (Xva - mu) / sd
    if Xte is not None:
        Xte = (Xte - mu) / sd
    return Xtr, Xva, Xte


def muat():
    """Muat dan potong dataset IMU gestur ponsel.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test
        X: float32 [N, 200, 6];  y: int64 [N]  (0..7)
    """
    sesi_dir = manifest.AKAR / "data" / "sesi-20261124-102721"
    X, y, parts = _bangun_dataset(sesi_dir)

    mask_tr = ~np.isin(parts, list(_PARTISIPAN_VAL | _PARTISIPAN_TEST))
    mask_va = np.isin(parts, list(_PARTISIPAN_VAL))
    mask_te = np.isin(parts, list(_PARTISIPAN_TEST))

    Xtr, ytr = X[mask_tr], y[mask_tr]
    Xva, yva = X[mask_va], y[mask_va]
    Xte, yte = X[mask_te], y[mask_te]

    Xtr, Xva, Xte = _normalisasi(Xtr, Xva, Xte)
    return Xtr, ytr, Xva, yva, Xte, yte
