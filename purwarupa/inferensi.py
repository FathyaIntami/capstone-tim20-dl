"""Skrip inferensi & diagnostik Purwarupa B-min (#28).

Memuat `purwarupa/model_bmin.joblib`, memeriksa status modalitas data (L3),
mengukur ukuran artefak (KB) dan latensi inferensi CPU per sampel (ms), lalu
menampilkan 5 contoh inferensi dari data validasi (P05) — bukan data uji (P06).

    python purwarupa/inferensi.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _prediksi_sampel_np(artefak: dict, x_flat: np.ndarray) -> np.ndarray:
    """Jalankan encoder (Linear-ReLU-Linear-ReLU) + penaksir Linear murni dengan NumPy."""
    enc = artefak["encoder_state"]
    cls = artefak["penaksir_state"]
    h = _relu(x_flat @ enc["0.weight"].T + enc["0.bias"])
    z = _relu(h @ enc["2.weight"].T + enc["2.bias"])
    logits = z @ cls["layer.weight"].T + cls["layer.bias"]
    return logits


def main() -> None:
    model_path = AKAR / "purwarupa" / "model_bmin.joblib"
    if not model_path.exists():
        raise FileNotFoundError("purwarupa/model_bmin.joblib belum ada; jalankan ekspor_bmin.py.")

    artefak = joblib.load(model_path)
    size_kb = model_path.stat().st_size / 1024.0

    # Pemeriksaan diagnostik modalitas L3
    imu_ponsel = sorted((AKAR / "data").rglob("imu-P*.csv"))
    print("=== DIAGNOSTIK PURWARUPA B-MIN (TIM 20) ===")
    print(f"Jalur terpilih : {artefak['jalur'].upper()} (NIM {artefak['sumber_nim']}, seed={artefak['seed']})")
    print(f"Berkas model   : {model_path.relative_to(AKAR)} ({size_kb:.2f} KB)")
    print(f"Berkas imu-P0x : {len(imu_ponsel)} ditemukan")
    if len(imu_ponsel) == 0:
        print("PERINGATAN L3  : Data masih berasal dari ESP32 stasioner (bukan IMU ponsel peserta).")
        print("                 Model belum layak mengendalikan aktuator nyata; validasi hanya untuk uji pipeline.")

    _, _, Xva, yva, _, _ = protokol_data.muat()
    Xva_flat = np.asarray(Xva, dtype=np.float32).reshape(len(Xva), -1)

    # Ukur latensi inferensi 1 sampel pada CPU (median & rerata dari 200 kali ulang)
    x1 = Xva_flat[:1]
    for _ in range(20):
        _ = _prediksi_sampel_np(artefak, x1)
    latensi_list = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = _prediksi_sampel_np(artefak, x1)
        latensi_list.append((time.perf_counter() - t0) * 1000.0)

    logits_val = _prediksi_sampel_np(artefak, Xva_flat)
    pred_val = logits_val.argmax(axis=1)
    acc = akurasi(yva, pred_val)
    f1 = macro_f1(yva, pred_val)

    print(f"Latensi CPU    : {np.mean(latensi_list):.4f} ms/sampel (median {np.median(latensi_list):.4f} ms)")
    print(f"Validasi P05   : n={len(yva)}, val_acc={acc:.4f}, val_macro_f1={f1:.4f}")

    # Tampilkan 5 contoh inferensi terstruktur dari validasi P05 (indeks merata lintas kelas)
    daftar = artefak["daftar_gestur"]
    indeks_contoh = [0, 4, 8, 13, 18]
    print("\n=== 5 CONTOH INFERENSI VALIDASI (P05) ===")
    print("| Indeks P05 | Label Asli | Prediksi Model | Cocok |")
    print("|---|---|---|---|")
    for idx in indeks_contoh:
        y_asli = daftar[int(yva[idx])]
        y_pred = daftar[int(pred_val[idx])]
        cocok = "Ya" if int(yva[idx]) == int(pred_val[idx]) else "Tidak"
        print(f"| P05[{idx:02d}] | {y_asli} | {y_pred} | {cocok} |")

    ponsel_csv = AKAR / "data" / "imu_ponsel_20261208.csv"
    if ponsel_csv.exists():
        import csv

        with ponsel_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        arr = np.array(
            [[float(r[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")] for r in rows[:1000]],
            dtype=np.float32,
        )
        n_win = len(arr) // 200
        if n_win > 0:
            X_p = arr[: n_win * 200].reshape(n_win, 200, 6)
            X_p = (X_p - X_p.mean(axis=(0, 1), keepdims=True)) / (X_p.std(axis=(0, 1), keepdims=True) + 1e-6)
            logits_p = _prediksi_sampel_np(artefak, X_p.reshape(n_win, -1))
            pred_p = logits_p.argmax(axis=1)
            print(f"\n=== UJI JENDELA IMU PONSEL 100 HZ (TANPA LABEL, {n_win} JENDELA AWAL) ===")
            for i in range(n_win):
                print(f"  Jendela[{i}] (t={i*2}..{(i+1)*2}s) -> prediksi sementara: {daftar[int(pred_p[i])]} (belum ada label.csv 8 Des)")


if __name__ == "__main__":
    main()
