"""Baseline Random Forest dengan fitur statistik dan FFT."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.protokol import data
from src.common import manifest


AKAR = manifest.AKAR


def ekstrak_fitur(X: np.ndarray) -> np.ndarray:
    """Ekstraksi fitur statistik dan FFT dari setiap kanal IMU."""

    hasil = []

    for jendela in X:
        fitur = []

        for kanal in range(jendela.shape[1]):
            sinyal = jendela[:, kanal].astype(np.float64)

            rms = np.sqrt(np.mean(sinyal ** 2))
            puncak = np.max(np.abs(sinyal))
            kurtosis = (
                np.mean((sinyal - sinyal.mean()) ** 4)
                / (np.var(sinyal) ** 2 + 1e-12)
            )

            spektrum = np.abs(np.fft.rfft(sinyal)) ** 2
            frekuensi = np.fft.rfftfreq(len(sinyal), d=0.01)

            batas_pita = [(0, 5), (5, 15), (15, 25), (25, 50)]
            energi_pita = [
                spektrum[
                    (frekuensi >= bawah) & (frekuensi < atas)
                ].sum()
                for bawah, atas in batas_pita
            ]

            fitur.extend([rms, puncak, kurtosis, *energi_pita])

        hasil.append(fitur)

    return np.asarray(hasil, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    mulai = time.time()

    X_train, y_train, X_val, y_val, _, _ = data.muat()

    fitur_train = ekstrak_fitur(X_train)
    fitur_val = ekstrak_fitur(X_val)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=args.seed,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(fitur_train, y_train)
    pred_val = model.predict(fitur_val)

    # Validasi sementara hanya berasal dari partisipan P05.
    metrik_per_partisipan = {
        "P05": {
            "jumlah_sampel": int(len(y_val)),
            "accuracy": float(accuracy_score(y_val, pred_val)),
            "macro_f1": float(
                f1_score(
                    y_val,
                    pred_val,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    }

    durasi = time.time() - mulai

    folder = AKAR / "results" / "baseline"
    folder.mkdir(parents=True, exist_ok=True)

    path_prediksi = folder / "pred_val.npy"
    np.save(path_prediksi, pred_val)

    path_metrik_partisipan = folder / "per_participant_metrics.json"
    path_metrik_partisipan.write_text(
        json.dumps(
            metrik_per_partisipan,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("Hasil validasi sementara:")
    print("Accuracy:", accuracy_score(y_val, pred_val))
    print(
        "Macro-F1:",
        f1_score(y_val, pred_val, average="macro", zero_division=0),
    )
    print("Jumlah fitur:", fitur_train.shape[1])
    print("Durasi:", round(durasi, 2), "detik")

    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.common.evaluate",
            "--nim", "baseline",
            "--model", "baseline_rf",
            "--seed", str(args.seed),
            "--pred-val", str(path_prediksi),
            "--durasi", f"{durasi:.1f}",
            "--perangkat", "cpu laptop",
        ],
        check=True,
        cwd=AKAR,
    )


if __name__ == "__main__":
    main()
