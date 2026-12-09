"""Ekspor artefak inferensi Purwarupa B-min (#28) ke format joblib.

Memilih jalur RNN (123450022, BiGRU h=32 lr=3e-4, seed=1) sebagai model DL dengan
skor validasi tertinggi di tim pada `data/imu_ponsel_windows.npz` (val_acc=0.2750,
val_macro_f1=0.2495) serta bobot ringan (~108.5 KB fp32), disertai catatan
keterbatasan provenance & sinkronisasi data 8 Desember 2026.

    python purwarupa/ekspor_bmin.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import akurasi, macro_f1
from src.protokol import data as protokol_data


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "rnn_mod", AKAR / "models" / "123450022" / "run.py"
    )
    rnn_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(rnn_mod)

    Xtr, ytr, Xva, yva, _, _ = protokol_data.muat()
    pred_val, _, model = rnn_mod.latih_dari_split(
        Xtr, ytr, Xva, None, seed=1, final=False
    )

    acc = akurasi(yva, pred_val)
    f1 = macro_f1(yva, pred_val)

    artefak = {
        "jalur": "rnn",
        "sumber_nim": "123450022",
        "seed": 1,
        "sumber_data": "data/imu_ponsel_windows.npz (8 Des 2026, 240x200x6 @ 100 Hz)",
        "catatan_batas": (
            "Pemangkasan simetris 720 s tanpa penanda sinkronisasi independen; "
            "performa rerata 3 seed masih mendekati acak sehingga belum layak "
            "untuk kendali aktuator Meja 5 Volt nyata."
        ),
        "daftar_gestur": list(protokol_data.DAFTAR_GESTUR),
        "hyperparams": dict(rnn_mod.HYPERPARAMS),
        "in_channels": int(Xtr.shape[2]),
        "num_classes": max(rnn_mod.JUMLAH_KELAS_TARGET, int(np.max(ytr)) + 1),
        "val_acc": float(acc),
        "val_macro_f1": float(f1),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }

    out_path = AKAR / "purwarupa" / "model_bmin.joblib"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefak, out_path, compress=3)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Artefak diekspor → {out_path.relative_to(AKAR)} ({size_kb:.2f} KB)")
    print(f"Validasi P05 (n={len(yva)}): val_acc={acc:.4f}, val_macro_f1={f1:.4f}")


if __name__ == "__main__":
    main()
