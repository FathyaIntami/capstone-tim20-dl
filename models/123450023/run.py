
"""Pelatihan dan eksperimen ablation jalur Transformer.

Contoh:
    python models/<nim>/run.py --seed 1 --varian baseline
    python models/<nim>/run.py --seed 1 --varian dropout0
    python models/<nim>/run.py --seed 1 --varian maxpool

Jangan gunakan --final selama Sprint 2.
"""
from __future__ import annotations

import argparse
import json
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

KONFIGURASI = {
    "baseline": {
        "dropout": 0.1,
        "pooling": "mean",
    },
    "dropout0": {
        "dropout": 0.0,
        "pooling": "mean",
    },
    "maxpool": {
        "dropout": 0.1,
        "pooling": "max",
    },
}


def hitung_metrik(y_asli, y_pred):
    """Menghitung accuracy dan macro-F1 tanpa mengakses data test."""
    y_asli = np.asarray(y_asli)
    y_pred = np.asarray(y_pred)

    accuracy = float(np.mean(y_asli == y_pred))
    semua_kelas = np.unique(np.concatenate([y_asli, y_pred]))

    f1_per_kelas = []

    for kelas in semua_kelas:
        tp = np.sum((y_asli == kelas) & (y_pred == kelas))
        fp = np.sum((y_asli != kelas) & (y_pred == kelas))
        fn = np.sum((y_asli == kelas) & (y_pred != kelas))

        penyebut = 2 * tp + fp + fn
        f1 = 0.0 if penyebut == 0 else (2 * tp) / penyebut
        f1_per_kelas.append(f1)

    macro_f1 = float(np.mean(f1_per_kelas))

    return {
        "val_acc": accuracy,
        "val_macro_f1": macro_f1,
    }


def latih_dan_prediksi(
    seed: int,
    varian: str,
    jumlah_epoch: int,
    final: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Melatih Transformer dan menghasilkan prediksi validasi."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xva = np.asarray(Xva, dtype=np.float32)
    ytr = np.asarray(ytr)
    yva = np.asarray(yva)

    if Xtr.ndim != 3 or Xva.ndim != 3:
        raise ValueError("Input harus berbentuk (data, waktu, kanal).")

    if Xtr.shape[1:] != Xva.shape[1:]:
        raise ValueError("Bentuk input train dan validasi tidak sama.")

    kelas = np.unique(ytr)

    if not set(np.unique(yva)).issubset(set(kelas)):
        raise ValueError("Ada kelas validasi yang tidak ditemukan di train.")

    ytr_indeks = np.searchsorted(kelas, ytr)

    X_train = torch.tensor(Xtr, dtype=torch.float32)
    y_train = torch.tensor(ytr_indeks, dtype=torch.long)
    X_validasi = torch.tensor(Xva, dtype=torch.float32)

    konfigurasi = KONFIGURASI[varian]
    dropout = konfigurasi["dropout"]
    pooling = konfigurasi["pooling"]

    class TransformerKlasifikasi(nn.Module):
        def __init__(
            self,
            jumlah_kanal: int,
            panjang_waktu: int,
            jumlah_kelas: int,
        ):
            super().__init__()

            d_model = 32

            self.proyeksi = nn.Linear(jumlah_kanal, d_model)

            self.posisi = nn.Parameter(
                torch.zeros(1, panjang_waktu, d_model)
            )
            nn.init.normal_(self.posisi, mean=0.0, std=0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=64,
                dropout=dropout,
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

            if pooling == "mean":
                x = x.mean(dim=1)
            elif pooling == "max":
                x = x.max(dim=1).values
            else:
                raise ValueError(f"Pooling tidak dikenal: {pooling}")

            x = self.normalisasi(x)
            return self.klasifikasi(x)

    model = TransformerKlasifikasi(
        jumlah_kanal=Xtr.shape[2],
        panjang_waktu=Xtr.shape[1],
        jumlah_kelas=len(kelas),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    loss_fn = nn.CrossEntropyLoss()

    ukuran_batch = 32
    generator = torch.Generator()
    generator.manual_seed(seed)

    model.train()

    for epoch in range(jumlah_epoch):
        urutan = torch.randperm(
            len(X_train),
            generator=generator,
        )

        total_loss = 0.0

        for i in range(0, len(X_train), ukuran_batch):
            indeks = urutan[i:i + ukuran_batch]

            xb = X_train[indeks]
            yb = y_train[indeks]

            optimizer.zero_grad()
            output = model(xb)
            loss = loss_fn(output, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(indeks)

        rata_loss = total_loss / len(X_train)
        print(
            f"Epoch {epoch + 1}/{jumlah_epoch} "
            f"- train_loss: {rata_loss:.4f}"
        )

    model.eval()

    with torch.no_grad():
        output_val = model(X_validasi)
        pred_val_indeks = output_val.argmax(dim=1).numpy()
        pred_val = kelas[pred_val_indeks]

        pred_test = None

        if final and Xte is not None:
            X_test = torch.tensor(
                np.asarray(Xte, dtype=np.float32),
                dtype=torch.float32,
            )
            output_test = model(X_test)
            pred_test_indeks = output_test.argmax(dim=1).numpy()
            pred_test = kelas[pred_test_indeks]

    return pred_val, pred_test, yva


def simpan_catatan_eksperimen(
    out: Path,
    seed: int,
    varian: str,
    jumlah_epoch: int,
    durasi: float,
    metrik: dict,
):
    file_json = out / "eksperimen.json"

    if file_json.exists():
        with open(file_json, encoding="utf-8") as f:
            riwayat = json.load(f)
    else:
        riwayat = []

    riwayat.append({
        "seed": seed,
        "varian": varian,
        "dropout": KONFIGURASI[varian]["dropout"],
        "pooling": KONFIGURASI[varian]["pooling"],
        "epoch": jumlah_epoch,
        "durasi_detik": round(durasi, 2),
        "metrik": metrik,
    })

    with open(file_json, "w", encoding="utf-8") as f:
        json.dump(riwayat, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--varian",
        choices=list(KONFIGURASI),
        default="baseline",
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument(
        "--final",
        action="store_true",
        help="Jangan digunakan selama Sprint 2.",
    )
    ap.add_argument("--perangkat", default="cpu laptop")

    a = ap.parse_args()

    if a.epochs < 1:
        ap.error("--epochs harus minimal 1.")

    if a.final:
        ap.error("Evaluasi test tidak digunakan selama Sprint 2.")

    print(f"Varian: {a.varian}")
    print(f"Seed: {a.seed}")
    print(f"Epoch: {a.epochs}")
    print(f"Konfigurasi: {KONFIGURASI[a.varian]}")

    t0 = time.time()

    pred_val, pred_test, y_val = latih_dan_prediksi(
        seed=a.seed,
        varian=a.varian,
        jumlah_epoch=a.epochs,
        final=False,
    )

    durasi = time.time() - t0
    metrik = hitung_metrik(y_val, pred_val)

    print("\nHASIL VALIDASI")
    print(f"Accuracy : {metrik['val_acc']:.6f}")
    print(f"Macro-F1 : {metrik['val_macro_f1']:.6f}")
    print(f"Durasi   : {durasi:.2f} detik")

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    nama_prediksi = (
        f"pred_val_{a.varian}_seed_{a.seed}.npy"
    )
    file_prediksi = out / nama_prediksi

    np.save(file_prediksi, np.asarray(pred_val))

    simpan_catatan_eksperimen(
        out=out,
        seed=a.seed,
        varian=a.varian,
        jumlah_epoch=a.epochs,
        durasi=durasi,
        metrik=metrik,
    )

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
        str(file_prediksi),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        a.perangkat,
    ]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
