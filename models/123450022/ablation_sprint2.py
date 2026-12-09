"""Skrip diagnostik, hyperparameter search, & ablation Sprint 2 — NIM 123450022 (Jalur RNN).

Menjalankan eksperimen pada protokol tim terbaru (`src/protokol/data.py` ->
`data/imu_ponsel_windows.npz`, 240 jendela 200x6 @ 100 Hz) sekaligus membandingkan
dengan arsip ESP32 (`muat_esp32()`):
1. Bukti modalitas (I0 ESP32 vs I1 IMU ponsel 8 Des `imu_ponsel_windows.npz`).
2. Uji geser label (G0 vs G1: +0/+1/+2/+3) menggunakan model RNN (BiGRU, seed=1).
3. Split acak per contoh (S0) vs LOPO per partisipan (S1) menggunakan model RNN (BiGRU, seed=1).
4. Pencarian hyperparameter & variasi arsitektur RNN (BiGRU vs UniGRU vs BiLSTM vs LastPool vs Tanpa LS/Aug, seed=1).
5. Evaluasi 3 seed (seed 1, 2, 3) pada konfigurasi akhir RNN beserta latensi CPU dan ukuran bobot.

    python models/123450022/ablation_sprint2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402
from run import ke_tensor_imu, latih_dari_split  # noqa: E402


def _muat_semua_imu_ponsel() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz_path = AKAR / "data" / "imu_ponsel_windows.npz"
    with np.load(npz_path, allow_pickle=False) as d:
        X = np.asarray(d["X"], dtype=np.float32)
        y_teks = np.char.lower(np.char.strip(d["y"].astype(str)))
        parts = np.char.upper(np.char.strip(d["partisipan"].astype(str)))
    y = np.array([protokol_data.LABEL_GESTUR[g] for g in y_teks], dtype=np.int64)
    return X, y, parts


def ablation_1_modalitas() -> None:
    print("\n=== ABLATION 1 (UTAMA): BUKTI MODALITAS (I0 ESP32 vs I1 IMU PONSEL) ===")
    X_p, y_p, parts_p = _muat_semua_imu_ponsel()
    print(f"I1 data/imu_ponsel_windows.npz: shape={X_p.shape}, std_acc={[round(float(x), 3) for x in X_p[:, :, :3].std(axis=(0, 1))]}, std_gyr={[round(float(x), 3) for x in X_p[:, :, 3:].std(axis=(0, 1))]}")
    for p in ["P01", "P02", "P03", "P04", "P05", "P06"]:
        print(f"  I1 {p}: {int((parts_p == p).sum())} jendela (200x6 @ 100 Hz)")

    ringkasan_path = Path(__file__).resolve().parent / "imu_ponsel_ringkasan.json"
    if ringkasan_path.exists():
        rk = json.loads(ringkasan_path.read_text("utf-8"))
        print(f"  Sumber mentah phyphox 8 Des: {rk['perangkat']} | {rk['waktu_mulai']} -> {rk['waktu_selesai']} | {rk['laju_acc_hz']} Hz -> {rk['baris_100hz']} baris @ 100 Hz")

    Xtr_e, _, Xva_e, _, Xte_e, _ = protokol_data.muat_esp32()
    print(f"I0 data/imu.csv (ESP32 stasioner 24 Nov): total kondisi lolos={len(Xtr_e)+len(Xva_e)+len(Xte_e)}/240 (train={len(Xtr_e)}, val={len(Xva_e)}, test={len(Xte_e)})")


def ablation_2_geser_label() -> None:
    print("\n=== ABLATION 2 (UTAMA): UJI GESER LABEL (G0 vs G1: +0..+3) [RNN BiGRU, seed=1] ===")
    X, y, parts = _muat_semua_imu_ponsel()
    m_tr = np.isin(parts, ["P01", "P02", "P03", "P04"])
    m_va = parts == "P05"
    Xtr, ytr_base = X[m_tr], y[m_tr]
    Xva, yva = X[m_va], y[m_va]

    for shift in [0, 1, 2, 3]:
        if shift == 0:
            Xtr_s, ytr_s = Xtr, ytr_base
            tag = "G0 (+0)"
        else:
            Xtr_s = Xtr[:-shift]
            ytr_s = ytr_base[shift:]
            tag = f"G1 (+{shift})"
        pv, _, _ = latih_dari_split(Xtr_s, ytr_s, Xva, None, seed=1, epochs=25)
        print(f"  {tag:8s} | n_train={len(Xtr_s):3d}, n_val={len(Xva):2d} | val_acc={akurasi(yva, pv):.4f} | val_macro_f1={macro_f1(yva, pv):.4f}")


def ablation_3_split() -> None:
    print("\n=== ABLATION 3: SPLIT ACAK PER CONTOH (S0) vs LOPO (S1) [RNN BiGRU, seed=1] ===")
    Xtr_l, ytr_l, Xva_l, yva_l, _, _ = protokol_data.muat()
    pv_lopo, _, _ = latih_dari_split(Xtr_l, ytr_l, Xva_l, None, seed=1)
    print(f"  S1 (LOPO P01-P04 -> P05) | n_train={len(Xtr_l)}, n_val={len(Xva_l)} | val_acc={akurasi(yva_l, pv_lopo):.4f} | val_macro_f1={macro_f1(yva_l, pv_lopo):.4f}")

    X_all, y_all, _ = _muat_semua_imu_ponsel()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    tr_idx, va_idx = next(sss.split(X_all, y_all))
    pv_rand, _, _ = latih_dari_split(X_all[tr_idx], y_all[tr_idx], X_all[va_idx], None, seed=1)
    print(f"  S0 (Acak 80/20 contoh)   | n_train={len(tr_idx)}, n_val={len(va_idx)} | val_acc={akurasi(y_all[va_idx], pv_rand):.4f} | val_macro_f1={macro_f1(y_all[va_idx], pv_rand):.4f}")


def _ukur_model(model: torch.nn.Module, x_sample: torch.Tensor) -> tuple[int, float, float]:
    n_params = sum(p.numel() for p in model.parameters())
    size_kb = (n_params * 4) / 1024.0
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = model(x_sample)
        t0 = time.perf_counter()
        n_rep = 50
        for _ in range(n_rep):
            _ = model(x_sample)
        lat_ms = ((time.perf_counter() - t0) / n_rep) * 1000.0
    return n_params, size_kb, lat_ms


def ablation_4_arsitektur_dan_hyperparams() -> None:
    print("\n=== ABLATION 4: PENCARIAN HYPERPARAMETER & VARIASI ARSITEKTUR RNN (seed=1) ===")
    Xtr, ytr, Xva, yva, _, _ = protokol_data.muat()
    x_sample = ke_tensor_imu(Xva[:1])

    varian = [
        ("M1 (Final: BiGRU h=32, lr=3e-4, mean+max, LS=0.1, aug)", dict(rnn_type="gru", bidirectional=True, pooling="mean_max", hidden_size=32, dropout=0.25, lr=3e-4, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
        ("M2 (Unidirectional GRU h=32, lr=3e-4)", dict(rnn_type="gru", bidirectional=False, pooling="mean_max", hidden_size=32, dropout=0.25, lr=3e-4, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
        ("M3 (Bidirectional LSTM h=32, lr=3e-4)", dict(rnn_type="lstm", bidirectional=True, pooling="mean_max", hidden_size=32, dropout=0.25, lr=3e-4, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
        ("M4 (BiGRU h=32 Last-Hidden-Only)", dict(rnn_type="gru", bidirectional=True, pooling="last", hidden_size=32, dropout=0.25, lr=3e-4, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
        ("M5 (BiGRU h=32 tanpa LS & tanpa Jitter)", dict(rnn_type="gru", bidirectional=True, pooling="mean_max", hidden_size=32, dropout=0.25, lr=3e-4, label_smoothing=0.0, jitter_std=0.0, epochs=40)),
        ("H1 (BiGRU h=64, lr=1e-3 — awal)", dict(rnn_type="gru", bidirectional=True, pooling="mean_max", hidden_size=64, dropout=0.25, lr=1e-3, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
        ("H2 (BiGRU h=128, lr=5e-4)", dict(rnn_type="gru", bidirectional=True, pooling="mean_max", hidden_size=128, dropout=0.30, lr=5e-4, label_smoothing=0.1, jitter_std=0.03, epochs=40)),
    ]

    for nama, kw in varian:
        t0 = time.perf_counter()
        pv, _, mdl = latih_dari_split(Xtr, ytr, Xva, None, seed=1, **kw)
        dur = time.perf_counter() - t0
        n_par, kb, lat_ms = _ukur_model(mdl, x_sample)
        print(f"  {nama:46s} | acc={akurasi(yva, pv):.4f} | f1={macro_f1(yva, pv):.4f} | dur={dur:.1f}s | params={n_par} ({kb:.1f} KB) | lat={lat_ms:.2f} ms")


def evaluasi_3_seed_akhir() -> None:
    print("\n=== HASIL 3 SEED KONFIGURASI AKHIR (M1 BiGRU) ===")
    Xtr, ytr, Xva, yva, _, _ = protokol_data.muat()
    accs, f1s, durs = [], [], []
    for s in [1, 2, 3]:
        t0 = time.perf_counter()
        pv, _, _ = latih_dari_split(Xtr, ytr, Xva, None, seed=s)
        dur = time.perf_counter() - t0
        a, f = akurasi(yva, pv), macro_f1(yva, pv)
        accs.append(a); f1s.append(f); durs.append(dur)
        print(f"  seed={s} | val_acc={a:.6f} | val_macro_f1={f:.6f} | durasi={dur:.2f}s")
    print(f"  Rerata ± sb | val_acc={np.mean(accs):.4f} ± {np.std(accs):.4f} | val_macro_f1={np.mean(f1s):.4f} ± {np.std(f1s):.4f} | durasi={np.mean(durs):.2f}s")


if __name__ == "__main__":
    ablation_1_modalitas()
    ablation_2_geser_label()
    ablation_3_split()
    ablation_4_arsitektur_dan_hyperparams()
    evaluasi_3_seed_akhir()
