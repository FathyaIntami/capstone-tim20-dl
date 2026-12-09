"""Jalur RNN (Bidirectional GRU) untuk klasifikasi 8 gestur dinamis IMU ponsel.

Penyempurnaan Sprint 2:
- Menghilangkan normalisasi ganda bila input dari `src.protokol.data.muat()` sudah ternormalisasi.
- Menggunakan konstanta `JUMLAH_KELAS_TARGET = 8` sesuai `rencana/t20-gestur-imu.yaml`.
- Menambahkan `label_smoothing=0.1`, `CosineAnnealingLR`, dan augmentasi Gaussian jitter saat latih.
- Mendukung variasi arsitektur (`gru`/`lstm`, `bidirectional`, `pooling`) untuk `ablation_sprint2.py`.

    python models/123450022/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"
JUMLAH_KELAS_TARGET = 8  # 8 gestur dinamis sesuai rencana/t20-gestur-imu.yaml

HYPERPARAMS = {
    "rnn_type": "gru",
    "bidirectional": True,
    "pooling": "mean_max",
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.25,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "label_smoothing": 0.1,
    "jitter_std": 0.03,
    "batch_size": 32,
    "epochs": 40,
}


def atur_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ke_tensor_imu(X: np.ndarray):
    """Ubah input simulasi (N, 16) maupun data IMU (N, T, 6) / (N, T*6) menjadi (N, T, C)."""
    import torch

    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[1] < arr.shape[2] and arr.shape[1] == 6:
            arr = np.transpose(arr, (0, 2, 1))
        return torch.from_numpy(arr)
    if arr.ndim == 2:
        if arr.shape[1] >= 60 and arr.shape[1] % 6 == 0:
            return torch.from_numpy(arr.reshape(arr.shape[0], arr.shape[1] // 6, 6))
        return torch.from_numpy(arr.reshape(arr.shape[0], arr.shape[1], 1))
    return torch.from_numpy(arr.reshape(arr.shape[0], 1, 1))


def bangun_model_rnn(
    in_channels: int,
    num_classes: int,
    *,
    rnn_type: str = "gru",
    bidirectional: bool = True,
    pooling: str = "mean_max",
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
):
    import torch
    from torch import nn

    class PengklasifikasiRNN(nn.Module):
        """Model RNN (GRU/LSTM) dengan pooling temporal untuk sekuens IMU."""

        def __init__(self) -> None:
            super().__init__()
            self.bidirectional = bidirectional
            self.pooling = pooling
            rnn_cls = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
            inter_drop = min(0.2, dropout) if num_layers > 1 else 0.0
            self.rnn = rnn_cls(
                input_size=in_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=inter_drop,
                bidirectional=bidirectional,
            )
            arah = 2 if bidirectional else 1
            out_dim = hidden_size * arah
            feat_dim = out_dim * 2 if pooling == "mean_max" else out_dim
            self.head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(p=dropout),
                nn.Linear(feat_dim, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.rnn(x)
            if self.pooling == "mean_max":
                feat = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
            else:
                feat = out[:, -1, :]
            return self.head(feat)

    return PengklasifikasiRNN()


def normalisasi_train_only(Xtr, Xva, Xte=None):
    """Normalisasi per kanal dari data latih saja bila input belum ternormalisasi."""
    perlu = (
        float(Xtr.mean().abs().item()) > 1e-2
        or float((Xtr.std() - 1.0).abs().item()) > 0.2
    )
    if not perlu:
        return Xtr, Xva, Xte
    mean = Xtr.mean(dim=(0, 1), keepdim=True)
    std = Xtr.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    if Xte is not None:
        Xte = (Xte - mean) / std
    return Xtr, Xva, Xte


def prediksi_batch(model, x, batch_size: int = 64) -> np.ndarray:
    import torch

    model.eval()
    hasil = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            logits = model(x[i : i + batch_size])
            hasil.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(hasil, axis=0)


def latih_dari_split(
    Xtr_raw: np.ndarray,
    ytr_raw: np.ndarray,
    Xva_raw: np.ndarray,
    Xte_raw: np.ndarray | None,
    *,
    seed: int,
    final: bool = False,
    rnn_type: str = HYPERPARAMS["rnn_type"],
    bidirectional: bool = HYPERPARAMS["bidirectional"],
    pooling: str = HYPERPARAMS["pooling"],
    hidden_size: int = HYPERPARAMS["hidden_size"],
    num_layers: int = HYPERPARAMS["num_layers"],
    dropout: float = HYPERPARAMS["dropout"],
    lr: float = HYPERPARAMS["lr"],
    weight_decay: float = HYPERPARAMS["weight_decay"],
    label_smoothing: float = HYPERPARAMS["label_smoothing"],
    jitter_std: float = HYPERPARAMS["jitter_std"],
    batch_size: int = HYPERPARAMS["batch_size"],
    epochs: int = HYPERPARAMS["epochs"],
) -> tuple[np.ndarray, np.ndarray | None, object]:
    """Latih RNN pada split yang diberikan dan kembalikan (pred_val, pred_test, model)."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    atur_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr = ke_tensor_imu(Xtr_raw)
    Xva = ke_tensor_imu(Xva_raw)
    Xte = ke_tensor_imu(Xte_raw) if (final and Xte_raw is not None) else None
    Xtr, Xva, Xte = normalisasi_train_only(Xtr, Xva, Xte)

    ytr = torch.as_tensor(np.asarray(ytr_raw), dtype=torch.long)
    num_classes = max(JUMLAH_KELAS_TARGET, int(ytr.max().item()) + 1)
    in_channels = Xtr.shape[2]
    n_epoch = epochs if in_channels == 6 else min(epochs, 15)

    model = bangun_model_rnn(
        in_channels=in_channels,
        num_classes=num_classes,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        pooling=pooling,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epoch, eta_min=1e-5)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(n_epoch):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if jitter_std > 0:
                xb = xb + torch.randn_like(xb) * jitter_std
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()

    pred_val = prediksi_batch(model, Xva.to(device))
    pred_test = prediksi_batch(model, Xte.to(device)) if Xte is not None else None
    return pred_val, pred_test, model


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih Bidirectional GRU pada split protokol tim dan kembalikan (pred_val, pred_test|None)."""
    Xtr_raw, ytr_raw, Xva_raw, _, Xte_raw, _ = data.muat()
    pred_val, pred_test, _ = latih_dari_split(
        Xtr_raw,
        ytr_raw,
        Xva_raw,
        Xte_raw,
        seed=seed,
        final=final,
    )
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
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
