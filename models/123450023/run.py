
"""Kerangka run.py anggota untuk jalur Transformer.

    python models/<nim>/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "trf"


def latih_dan_prediksi(
    seed: int, final: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih Transformer Encoder dan hasilkan prediksi validasi/test."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr, ytr, Xva, _, Xte, _ = data.muat()

    # Data protokol berbentuk (jumlah_data, 200, 6).
    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)

    if Xtr.ndim != 3 or Xva.ndim != 3:
        raise ValueError(
            "Input harus berbentuk (jumlah_data, panjang_waktu, kanal). "
            f"Diperoleh Xtr={Xtr.shape}, Xva={Xva.shape}"
        )

    if Xtr.shape[1:] != Xva.shape[1:]:
        raise ValueError("Bentuk input train dan validasi tidak sama.")

    # Mengubah label asli menjadi indeks kelas.
    kelas = np.unique(ytr)
    ytr_indeks = np.searchsorted(kelas, np.asarray(ytr))

    X_train = torch.tensor(Xtr, dtype=torch.float32)
    y_train = torch.tensor(ytr_indeks, dtype=torch.long)

    X_validasi = torch.tensor(Xva, dtype=torch.float32)

    # ---- MODEL TRANSFORMER ENCODER ----
    class TransformerKlasifikasi(nn.Module):
        def __init__(
            self,
            jumlah_kanal: int,
            panjang_waktu: int,
            jumlah_kelas: int,
        ):
            super().__init__()

            d_model = 32

            # Proyeksi setiap langkah waktu ke embedding.
            self.proyeksi = nn.Linear(jumlah_kanal, d_model)

            # Positional embedding untuk urutan waktu.
            self.posisi = nn.Parameter(
                torch.zeros(1, panjang_waktu, d_model)
            )
            nn.init.normal_(self.posisi, mean=0.0, std=0.02)

            # Transformer Encoder.
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=64,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
            )

            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=2,
            )

            self.normalisasi = nn.LayerNorm(d_model)
            self.klasifikasi = nn.Linear(d_model, jumlah_kelas)

        def forward(self, x):
            x = self.proyeksi(x)
            x = x + self.posisi[:, :x.shape[1], :]
            x = self.encoder(x)

            # Mean pooling seluruh representasi waktu.
            x = x.mean(dim=1)
            x = self.normalisasi(x)

            return self.klasifikasi(x)

    model = TransformerKlasifikasi(
        jumlah_kanal=Xtr.shape[2],
        panjang_waktu=Xtr.shape[1],
        jumlah_kelas=len(kelas),
    )

    # Optimizer AdamW untuk pelatihan Transformer.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    loss_fn = nn.CrossEntropyLoss()

    # Pelatihan singkat untuk menguji pipeline pada data simulasi.
    model.train()
    jumlah_epoch = 2
    ukuran_batch = 32

    generator = torch.Generator()
    generator.manual_seed(seed)

    for _ in range(jumlah_epoch):
        urutan = torch.randperm(
            len(X_train),
            generator=generator,
        )

        for i in range(0, len(X_train), ukuran_batch):
            indeks = urutan[i:i + ukuran_batch]

            xb = X_train[indeks]
            yb = y_train[indeks]

            optimizer.zero_grad()
            output = model(xb)
            loss = loss_fn(output, yb)
            loss.backward()
            optimizer.step()

    # Prediksi data validasi.
    model.eval()

    with torch.no_grad():
        output_val = model(X_validasi)
        pred_val_indeks = output_val.argmax(dim=1).numpy()
        pred_val = kelas[pred_val_indeks]

        pred_test = None

        # Data test hanya diprediksi jika --final digunakan.
        if final and Xte is not None:
            X_test = torch.tensor(
                np.asarray(Xte, dtype=np.float32),
                dtype=torch.float32,
            )
            output_test = model(X_test)
            pred_test_indeks = output_test.argmax(dim=1).numpy()
            pred_test = kelas[pred_test_indeks]

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--final",
        action="store_true",
        help="sprint terakhir: evaluasi data uji sekali",
    )
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "pred_val.npy", np.asarray(pred_val))

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(a.seed),
        "--pred-val",
        str(out / "pred_val.npy"),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]

    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
