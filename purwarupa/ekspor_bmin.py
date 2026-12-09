"""Ekspor artefak inferensi Purwarupa B-min (#28) ke format joblib.

Memilih model terbaik tim pada data Sprint 1 apa adanya (AE 123450057,
val_acc=0.2609, val_macro_f1=0.2068) dengan menyertakan catatan pembatasan
Status L3 dan perbandingan kandidat jalur RNN (123450022) & baseline_rf.

    python purwarupa/ekspor_bmin.py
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

from src.common.evaluate import akurasi, macro_f1
from src.protokol import data as protokol_data


def main() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ae_mod", AKAR / "models" / "123450057" / "run.py"
    )
    ae_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(ae_mod)

    Xtr, ytr, Xva, yva, _, _ = protokol_data.muat()
    model_ae, model_penaksir, pred_val = ae_mod.latih_dan_prediksi(seed=1)

    acc = akurasi(yva, pred_val)
    f1 = macro_f1(yva, pred_val)

    artefak = {
        "jalur": "ae",
        "sumber_nim": "123450057",
        "seed": 1,
        "status_data": "L3 (ESP32 stasioner sesi 24 Nov 2026; belum ada imu-P0x.csv)",
        "daftar_gestur": list(protokol_data.DAFTAR_GESTUR),
        "jumlah_fitur": int(Xtr.shape[1] * Xtr.shape[2]),
        "jumlah_kelas": int(len(np.unique(ytr))),
        "val_acc": float(acc),
        "val_macro_f1": float(f1),
        "encoder_state": {k: v.cpu().numpy() for k, v in model_ae.encoder.state_dict().items()},
        "penaksir_state": {k: v.cpu().numpy() for k, v in model_penaksir.state_dict().items()},
    }

    out_path = AKAR / "purwarupa" / "model_bmin.joblib"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefak, out_path, compress=3)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Artefak diekspor → {out_path.relative_to(AKAR)} ({size_kb:.2f} KB)")
    print(f"Validasi P05 (n={len(yva)}): val_acc={acc:.4f}, val_macro_f1={f1:.4f}")


if __name__ == "__main__":
    main()
