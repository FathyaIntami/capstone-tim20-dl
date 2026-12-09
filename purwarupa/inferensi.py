"""Skrip inferensi & diagnostik Purwarupa B-min (#28).

Memuat `purwarupa/model_bmin.joblib` (jalur RNN BiGRU h=32, NIM 123450022),
memeriksa provenance data `imu_ponsel_windows.npz`, mengukur ukuran artefak (KB)
dan latensi inferensi CPU per sampel (ms), lalu menampilkan 5 contoh inferensi
dari data validasi (`P05`) — bukan data uji (`P06`).

    python purwarupa/inferensi.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import akurasi, macro_f1  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402


def _bangun_model_dari_artefak(artefak: dict) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location(
        "rnn_mod", AKAR / "models" / "123450022" / "run.py"
    )
    rnn_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(rnn_mod)

    hp = artefak["hyperparams"]
    model = rnn_mod.bangun_model_rnn(
        in_channels=artefak["in_channels"],
        num_classes=artefak["num_classes"],
        rnn_type=hp["rnn_type"],
        bidirectional=hp["bidirectional"],
        pooling=hp["pooling"],
        hidden_size=hp["hidden_size"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(artefak["state_dict"])
    model.eval()
    return model


def main() -> None:
    model_path = AKAR / "purwarupa" / "model_bmin.joblib"
    if not model_path.exists():
        raise FileNotFoundError("purwarupa/model_bmin.joblib belum ada; jalankan ekspor_bmin.py.")

    artefak = joblib.load(model_path)
    size_kb = model_path.stat().st_size / 1024.0
    model = _bangun_model_dari_artefak(artefak)

    print("=== DIAGNOSTIK PURWARUPA B-MIN (TIM 20) ===")
    print(f"Jalur terpilih : {artefak['jalur'].upper()} BiGRU h={artefak['hyperparams']['hidden_size']} (NIM {artefak['sumber_nim']}, seed={artefak['seed']})")
    print(f"Berkas model   : {model_path.relative_to(AKAR)} ({size_kb:.2f} KB)")
    print(f"Sumber data    : {artefak['sumber_data']}")
    print(f"Catatan batas  : {artefak['catatan_batas']}")

    _, _, Xva, yva, _, _ = protokol_data.muat()
    Xva_t = torch.from_numpy(np.asarray(Xva, dtype=np.float32))
    x1 = Xva_t[:1]

    with torch.no_grad():
        for _ in range(10):
            _ = model(x1)
        latensi_list = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model(x1)
            latensi_list.append((time.perf_counter() - t0) * 1000.0)
        pred_val = model(Xva_t).argmax(dim=1).numpy()

    acc = akurasi(yva, pred_val)
    f1 = macro_f1(yva, pred_val)

    print(f"Latensi CPU    : {np.mean(latensi_list):.2f} ms/sampel (median {np.median(latensi_list):.2f} ms)")
    print(f"Validasi P05   : n={len(yva)}, val_acc={acc:.4f}, val_macro_f1={f1:.4f}")

    # Pilih 5 indeks validasi P05 yang representatif lintas gestur
    daftar = artefak["daftar_gestur"]
    indeks_contoh = [0, 8, 16, 24, 34]
    print("\n=== 5 CONTOH INFERENSI VALIDASI (P05) ===")
    print("| Indeks P05 | Label Asli | Prediksi Model | Cocok |")
    print("|---|---|---|---|")
    for idx in indeks_contoh:
        y_asli = daftar[int(yva[idx])]
        y_pred = daftar[int(pred_val[idx])]
        cocok = "Ya" if int(yva[idx]) == int(pred_val[idx]) else "Tidak"
        print(f"| P05[{idx:02d}] | {y_asli} | {y_pred} | {cocok} |")


if __name__ == "__main__":
    main()
