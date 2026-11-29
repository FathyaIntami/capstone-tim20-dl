"""Eksperimen kedua Random Forest untuk pembanding baseline awal."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.protokol import data
import importlib
ekstrak_fitur = importlib.import_module("models.123450057.baseline_rf").ekstrak_fitur


def main():
    seed = 2026
    mulai = time.time()

    X_train, y_train, X_val, y_val, _, _ = data.muat()

    fitur_train = ekstrak_fitur(X_train)
    fitur_val = ekstrak_fitur(X_val)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(fitur_train, y_train)
    prediksi = model.predict(fitur_val)

    labels = np.arange(data.JUMLAH_GESTUR)
    accuracy = accuracy_score(y_val, prediksi)
    macro_f1 = f1_score(
        y_val, prediksi,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    durasi = round(time.time() - mulai, 2)

    folder = (
        Path(__file__).resolve().parents[2]
        / "results" / "baseline" / "experiment_2"
    )
    folder.mkdir(parents=True, exist_ok=True)

    np.save(folder / "pred_val.npy", prediksi)

    hasil = {
        "model": "baseline_rf_experiment_2",
        "seed": seed,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "jumlah_fitur": int(fitur_train.shape[1]),
        "durasi_detik": durasi,
        "konfigurasi": {
            "n_estimators": 500,
            "max_depth": 8,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
    }

    with open(folder / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    laporan = classification_report(
        y_val,
        prediksi,
        labels=labels,
        target_names=data.DAFTAR_GESTUR,
        zero_division=0,
    )
    (folder / "classification_report.txt").write_text(
        laporan, encoding="utf-8"
    )

    print("\nRANDOM FOREST EKSPERIMEN 2")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Fitur    : {fitur_train.shape[1]}")
    print(f"Durasi   : {durasi} detik")
    print(f"Hasil    : {folder}")
    print("\n", laporan)


if __name__ == "__main__":
    main()
