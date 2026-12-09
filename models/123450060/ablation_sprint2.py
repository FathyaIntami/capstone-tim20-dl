"""Skrip diagnostik & ablation Sprint 2 — NIM 123450060 (Jalur CNN).

Menjalankan 4 ablation yang dianjurkan pembimbing tanpa mengubah protokol tim yang dibekukan:
1. Bukti modalitas (I0 vs I1): pemeriksaan keberadaan imu-P0x.csv, mutu imu.csv (ESP32), dan kamera (1 fps).
2. Uji geser label (G0 vs G1: geser +1/+2/+3 kondisi) dengan model sederhana non-DL (LogisticRegression).
3. Split acak per contoh (S0) vs per partisipan / LOPO (S1) pada CNN & LogisticRegression.
4. Variasi arsitektur/regularisasi CNN (M0..M3) pada protokol tim yang dibekukan (seed=1).

Jalankan:
    python models/123450060/ablation_sprint2.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch  # impor torch lebih dulu sebelum numpy/sklearn untuk menghindari konflik DLL Windows
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402
from run import HYPERPARAMS, latih_dan_prediksi  # noqa: E402


def _ekstrak_fitur_imu(X: np.ndarray) -> np.ndarray:
    """Fitur statistik sederhana (mean, std, min, max, rms) per kanal -> [N, 30]."""
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    rms = np.sqrt((X ** 2).mean(axis=1))
    return np.hstack([mu, sd, mn, mx, rms]).astype(np.float32)


def ablation_1_bukti_modalitas() -> None:
    print("\n=== ABLATION 1 (UTAMA): BUKTI MODALITAS (I0 vs I1) ===")
    data_dir = AKAR / "data"
    imu_ponsel = sorted(data_dir.rglob("imu-P*.csv"))
    print(f"I1 (berkas imu-P0x.csv dari ponsel): ditemukan {len(imu_ponsel)} berkas")

    waktu, sinyal, baris_label = protokol_data._baca_data()
    dt = np.diff(waktu)
    laju_median = 1.0 / np.median(dt[dt > 0])

    with open(data_dir / "imu.csv", newline="", encoding="utf-8-sig") as f:
        r_imu = csv.DictReader(f)
        kanal_unik = sorted({r["imu"] for r in r_imu})

    with open(data_dir / "kamera_index.csv", newline="", encoding="utf-8-sig") as f:
        cam_rows = list(csv.DictReader(f))
    t_cam = np.array([float(r["t_host"]) for r in cam_rows])
    cam_fps = 1.0 / np.median(np.diff(t_cam))

    print(f"I0 imu.csv: kanal={kanal_unik}, laju_median={laju_median:.1f} Hz, baris_unik={len(waktu)}")
    print(f"I0 kamera : {len(cam_rows)} bingkai, laju_median={cam_fps:.2f} fps")

    # Ringkasan per partisipan berdasarkan filter kualitas protokol tim
    for p in ["P01", "P02", "P03", "P04", "P05", "P06"]:
        sub = [r for r in baris_label if r["partisipan"].strip().upper() == p]
        t0 = min(float(r["t_mulai_host"]) for r in sub)
        t1 = max(float(r["t_selesai_host"]) for r in sub)
        lolos = 0
        for r in sub:
            mulai = float(r["t_mulai_host"]) + 1.0
            selesai = float(r["t_selesai_host"])
            kiri = np.searchsorted(waktu, mulai, side="left")
            kanan = np.searchsorted(waktu, selesai, side="right")
            w = waktu[kiri:kanan]
            if len(w) >= 2 and (w[-1] - w[0]) >= protokol_data.AMBANG_DURASI and np.max(np.diff(w)) <= protokol_data.AMBANG_GAP:
                lolos += 1
        n_cam = int(((t_cam >= t0) & (t_cam <= t1)).sum())
        print(f"  {p}: durasi={t1-t0:.1f}s, kondisi_label={len(sub)}, lolos_imu={lolos}, bingkai_kamera={n_cam}")


def _muat_semua_jendela_imu() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muat semua kondisi yang lolos filter kualitas beserta partisipan-nya."""
    waktu, sinyal, baris_label = protokol_data._baca_data()
    langkah = 1.0 / protokol_data.FREKUENSI_TARGET
    offset = np.arange(protokol_data.PANJANG_JENDELA) * langkah
    X, y, parts = [], [], []
    for r in baris_label:
        g = r["gestur"].strip().lower()
        p = r["partisipan"].strip().upper()
        if g not in protokol_data.LABEL_GESTUR:
            continue
        mulai = float(r["t_mulai_host"]) + 1.0
        selesai = float(r["t_selesai_host"])
        kiri = np.searchsorted(waktu, mulai, side="left")
        kanan = np.searchsorted(waktu, selesai, side="right")
        wk, sk = waktu[kiri:kanan], sinyal[kiri:kanan]
        if len(wk) < 2 or (wk[-1] - wk[0]) < protokol_data.AMBANG_DURASI or np.max(np.diff(wk)) > protokol_data.AMBANG_GAP:
            continue
        wt = wk[0] + offset
        if wt[-1] > wk[-1] + 1e-9:
            continue
        jen = np.column_stack([np.interp(wt, wk, sk[:, c]) for c in range(protokol_data.KANAL)])
        X.append(jen)
        y.append(protokol_data.LABEL_GESTUR[g])
        parts.append(p)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(parts)


def _muat_fitur_kamera() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ekstrak fitur ringan (mean & diff frame 16x12 grayscale) dari kamera 1 fps per kondisi."""
    data_dir = AKAR / "data"
    with open(data_dir / "kamera_index.csv", newline="", encoding="utf-8-sig") as f:
        cam_rows = list(csv.DictReader(f))
    t_cam = np.array([float(r["t_host"]) for r in cam_rows])
    files = [r["berkas"] for r in cam_rows]

    with open(data_dir / "label.csv", newline="", encoding="utf-8-sig") as f:
        baris_label = list(csv.DictReader(f))

    cache: dict[str, np.ndarray] = {}
    def baca_kecil(nama: str) -> np.ndarray:
        if nama not in cache:
            im = Image.open(data_dir / "kamera" / nama).convert("L").resize((16, 12))
            cache[nama] = np.asarray(im, dtype=np.float32).ravel() / 255.0
        return cache[nama]

    X, y, parts = [], [], []
    for r in baris_label:
        g = r["gestur"].strip().lower()
        p = r["partisipan"].strip().upper()
        if g not in protokol_data.LABEL_GESTUR:
            continue
        t0, t1 = float(r["t_mulai_host"]), float(r["t_selesai_host"])
        idx = np.where((t_cam >= t0) & (t_cam <= t1))[0]
        if len(idx) == 0:
            continue
        frames = np.stack([baca_kecil(files[i]) for i in idx], axis=0)
        mean_f = frames.mean(axis=0)
        diff_f = np.abs(np.diff(frames, axis=0)).mean(axis=0) if len(frames) > 1 else np.zeros_like(mean_f)
        X.append(np.concatenate([mean_f, diff_f]))
        y.append(protokol_data.LABEL_GESTUR[g])
        parts.append(p)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(parts)


def ablation_2_geser_label() -> None:
    print("\n=== ABLATION 2 (UTAMA): UJI GESER LABEL (G0 vs G1: +1/+2/+3) [Non-DL LogReg, seed=2026] ===")
    X_imu, y_imu, p_imu = _muat_semua_jendela_imu()
    F_imu = _ekstrak_fitur_imu(X_imu)

    X_cam, y_cam, p_cam = _muat_fitur_kamera()

    for nama_mod, F, y, parts in [("IMU ESP32", F_imu, y_imu, p_imu), ("Kamera 1fps", X_cam, y_cam, p_cam)]:
        print(f"Modalitas: {nama_mod} (total={len(y)})")
        for shift in [0, 1, 2, 3]:
            if shift > 0:
                # Geser label ke kondisi +shift dalam urutan waktu (hapus ujung agar panjang cocok)
                F_s = F[:-shift]
                y_s = y[shift:]
                p_s = parts[:-shift]
            else:
                F_s, y_s, p_s = F, y, parts
            m_tr = np.isin(p_s, ["P01", "P02", "P03", "P04"])
            m_va = p_s == "P05"
            sc = StandardScaler()
            Xtr = sc.fit_transform(F_s[m_tr])
            Xva = sc.transform(F_s[m_va])
            clf = LogisticRegression(max_iter=1000, random_state=2026)
            clf.fit(Xtr, y_s[m_tr])
            pred = clf.predict(Xva)
            print(f"  geser=+{shift}: n_tr={m_tr.sum()}, n_va={m_va.sum()}, val_acc={akurasi(y_s[m_va], pred):.4f}, val_macro_f1={macro_f1(y_s[m_va], pred):.4f}")


def ablation_3_split_acak_vs_lopo() -> None:
    print("\n=== ABLATION 3: SPLIT ACAK PER CONTOH (S0) VS LOPO (S1) [seed=1] ===")
    X, y, parts = _muat_semua_jendela_imu()

    # S1: LOPO (P01-P04 train, P05 val)
    m_tr = np.isin(parts, ["P01", "P02", "P03", "P04"])
    m_va = parts == "P05"
    Xtr1, ytr1, Xva1, yva1 = X[m_tr], y[m_tr], X[m_va], y[m_va]
    mu1, sd1 = Xtr1.mean((0, 1), keepdims=True), Xtr1.std((0, 1), keepdims=True) + 1e-6
    pred_cnn_s1, _ = latih_dan_prediksi(1, False, HYPERPARAMS, ((Xtr1 - mu1) / sd1, ytr1, (Xva1 - mu1) / sd1, yva1, None, None))
    sc1 = StandardScaler()
    clf1 = LogisticRegression(max_iter=1000, random_state=2026).fit(sc1.fit_transform(_ekstrak_fitur_imu(Xtr1)), ytr1)
    pred_lr_s1 = clf1.predict(sc1.transform(_ekstrak_fitur_imu(Xva1)))
    print(f"  S1 (LOPO P05)    : CNN acc={akurasi(yva1, pred_cnn_s1):.4f}, f1={macro_f1(yva1, pred_cnn_s1):.4f} | LogReg acc={akurasi(yva1, pred_lr_s1):.4f}, f1={macro_f1(yva1, pred_lr_s1):.4f}")

    # S0: Acak per contoh (80/20 stratified, mencampur P01-P06)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    tr_idx, va_idx = next(sss.split(X, y))
    Xtr0, ytr0, Xva0, yva0 = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
    mu0, sd0 = Xtr0.mean((0, 1), keepdims=True), Xtr0.std((0, 1), keepdims=True) + 1e-6
    pred_cnn_s0, _ = latih_dan_prediksi(1, False, HYPERPARAMS, ((Xtr0 - mu0) / sd0, ytr0, (Xva0 - mu0) / sd0, yva0, None, None))
    sc0 = StandardScaler()
    clf0 = LogisticRegression(max_iter=1000, random_state=2026).fit(sc0.fit_transform(_ekstrak_fitur_imu(Xtr0)), ytr0)
    pred_lr_s0 = clf0.predict(sc0.transform(_ekstrak_fitur_imu(Xva0)))
    print(f"  S0 (Acak contoh) : CNN acc={akurasi(yva0, pred_cnn_s0):.4f}, f1={macro_f1(yva0, pred_cnn_s0):.4f} | LogReg acc={akurasi(yva0, pred_lr_s0):.4f}, f1={macro_f1(yva0, pred_lr_s0):.4f}")


def ablation_4_varian_cnn() -> None:
    print("\n=== ABLATION 4: VARIASI KOMPONEN CNN PADA PROTOKOL TIM [seed=1] ===")
    dataset = protokol_data.muat()
    _, _, _, yva, _, _ = dataset
    varian = [
        ("M1 (Akhir: ResCNN + LS0.1 + Drop0.4 + Aug)", dict(HYPERPARAMS)),
        ("M2 (Tanpa Augmentasi)", {**HYPERPARAMS, "jitter_std": 0.0, "shift_max": 0}),
        ("M3 (Tanpa Dropout & Label Smoothing)", {**HYPERPARAMS, "dropout": 0.0, "label_smoothing": 0.0}),
        ("M4 (Kapasitas kecil [32,64,128], k=5)", {**HYPERPARAMS, "channels": [32, 64, 128], "kernel_size": 5}),
    ]
    for nama, hp in varian:
        pred, _ = latih_dan_prediksi(1, False, hp, dataset)
        print(f"  {nama}: val_acc={akurasi(yva, pred):.4f}, val_macro_f1={macro_f1(yva, pred):.4f}")


if __name__ == "__main__":
    ablation_1_bukti_modalitas()
    ablation_2_geser_label()
    ablation_3_split_acak_vs_lopo()
    ablation_4_varian_cnn()
