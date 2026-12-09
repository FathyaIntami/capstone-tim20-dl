"""Pemeriksaan mutu data dan integritas protokol Tim 20 (Neuron).

Dijalankan melalui:
    python -m src.protokol.mutu
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.common.manifest import data_hash
from src.protokol.data import muat

AKAR = Path(__file__).resolve().parents[2]
DATA_DIR = AKAR / "data"


def main() -> None:
    print("=== PEMERIKSAAN MUTU DATA TIM 20 (NEURON) ===")

    # 1. Cek MANIFEST.json dan berkas mentah/jendela
    manifest_path = DATA_DIR / "MANIFEST.json"
    assert manifest_path.exists(), "data/MANIFEST.json tidak ditemukan!"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel in manifest.get("berkas", []):
        p = AKAR / rel
        status = "ADA" if p.exists() else "HILANG"
        print(f"- Berkas {rel}: {status}")
        assert p.exists(), f"Berkas wajib {rel} tidak ditemukan di data/!"

    npz_path = DATA_DIR / "imu_ponsel_windows.npz"
    print(f"- Berkas data/imu_ponsel_windows.npz: {'ADA' if npz_path.exists() else 'TIDAK ADA (fallback ke ESP32)'}")

    # 2. Verifikasi data_hash
    dh = data_hash()
    print(f"- data_hash (MANIFEST): {dh}")

    # 3. Verifikasi pemuatan dan pembagian LOPO partisipan (P01-P04 / P05 / P06)
    X_train, y_train, X_val, y_val, X_test, y_test = muat()
    print(f"- Bentuk tensor: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    assert X_train.ndim == 3 and X_train.shape[1:] == (200, 6), f"Bentuk X_train tidak sesuai: {X_train.shape}"
    assert not np.isnan(X_train).any() and not np.isnan(X_val).any(), "Ditemukan nilai NaN pada fitur!"

    # 4. Verifikasi cakupan 8 kelas gestur
    kelas_train = np.unique(y_train)
    kelas_val = np.unique(y_val)
    print(f"- Cakupan kelas: train={len(kelas_train)} kelas ({kelas_train.tolist()}), val={len(kelas_val)} kelas")
    assert len(kelas_train) == 8 and len(kelas_val) == 8, "Cakupan 8 kelas tidak lengkap!"

    # 5. Uji cepat geser label (+0 vs +2 kondisi) pada data validasi
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    def fitur_ringkas(X: np.ndarray) -> np.ndarray:
        return np.concatenate([X.mean(axis=1), X.std(axis=1), np.abs(np.fft.rfft(X, axis=1)).mean(axis=1)], axis=1)

    F_tr, F_va = fitur_ringkas(X_train), fitur_ringkas(X_val)
    clf0 = RandomForestClassifier(n_estimators=100, random_state=1).fit(F_tr, y_train)
    acc0 = accuracy_score(y_val, clf0.predict(F_va))

    clf2 = RandomForestClassifier(n_estimators=100, random_state=1).fit(F_tr[:-2], y_train[2:])
    acc2 = accuracy_score(y_val[2:], clf2.predict(F_va[:-2]))
    print(f"- Diagnostik uji geser label (RF seed=1): shift+0={acc0:.4f}, shift+2={acc2:.4f}")
    print("STATUS MUTU: LOLOS (siap menjalankan pytest dan run_all.py)")


if __name__ == "__main__":
    main()
