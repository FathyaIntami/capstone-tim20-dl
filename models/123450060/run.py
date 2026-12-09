"""Model CNN 1-D (Residual) untuk kasus Gestur Dinamis IMU — NIM 123450060, jalur 'cnn'.

Penyempurnaan Sprint 2 dari temuan Sprint 1:
- Menambahkan koneksi residual (ResConvBlock) agar aliran gradien lebih stabil.
- Menggunakan Label Smoothing (0.1) pada CrossEntropyLoss untuk mencegah overconfidence
  pada dataset kecil (118 sampel latih).
- Memilih bobot terbaik berdasarkan val_loss terendah (lebih mulus daripada val_f1 pada
  n_val=23 yang diskret).

Jalankan:
    python models/123450060/run.py --seed 1
    python models/123450060/run.py --seed 2
    python models/123450060/run.py --seed 3
    python models/123450060/run.py --seed 1 --final   # HANYA di sprint terakhir
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "123450060"
JALUR = "cnn"

HYPERPARAMS = dict(
    lr=3e-4,
    weight_decay=1e-4,
    batch_size=16,
    epochs=150,
    dropout=0.4,
    channels=[64, 128, 256],
    kernel_size=7,
    patience=25,
    label_smoothing=0.1,
    jitter_std=0.05,
    shift_max=10,
)


def augment(X: torch.Tensor, rng: torch.Generator, hp: dict) -> torch.Tensor:
    """Jitter Gaussian + random time-shift untuk input [B, T, C]."""
    if hp["jitter_std"] > 0:
        noise = torch.zeros_like(X).normal_(std=hp["jitter_std"], generator=rng)
        X = X + noise
    shift_max = hp["shift_max"]
    if shift_max > 0:
        shift = int(torch.randint(-shift_max, shift_max + 1, (1,), generator=rng).item())
        if shift != 0:
            X = torch.roll(X, shifts=shift, dims=1)
            if shift > 0:
                X[:, :shift, :] = 0.0
            else:
                X[:, shift:, :] = 0.0
    return X


class ResConvBlock(nn.Module):
    """Residual Conv1d block: (Conv1d → BN → GELU → Drop → Conv1d → BN) + Skip → GELU → MaxPool."""

    def __init__(self, c_in: int, c_out: int, k: int = 7, drop: float = 0.4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c_out),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(c_out, c_out, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c_out),
        )
        self.skip = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()
        self.act = nn.GELU()
        self.pool = nn.MaxPool1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv(x) + self.skip(x))
        return self.pool(out)


class IMUConvNet(nn.Module):
    """Residual CNN 1D untuk deret waktu IMU 6 kanal → 8 kelas gestur."""

    def __init__(self, n_kelas: int = 8, hp: dict | None = None) -> None:
        super().__init__()
        hp = hp or HYPERPARAMS
        channels = hp["channels"]
        k = hp["kernel_size"]
        drop = hp["dropout"]
        self.blok = nn.Sequential(
            ResConvBlock(6, channels[0], k, drop),
            ResConvBlock(channels[0], channels[1], k, drop),
            ResConvBlock(channels[1], channels[2], k, drop),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[2], 128),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.blok(x)
        x = self.gap(x)
        return self.head(x)


def latih_dan_prediksi(
    seed: int,
    final: bool,
    hp: dict | None = None,
    dataset: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih CNN dan kembalikan (pred_val, pred_test|None)."""
    hp = hp or HYPERPARAMS
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = torch.Generator()
    rng.manual_seed(seed)

    if dataset is None:
        Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    else:
        Xtr, ytr, Xva, yva, Xte, _ = dataset
    n_kelas = int(np.max(np.concatenate([ytr, yva]))) + 1

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xva_t = torch.from_numpy(Xva).float()
    yva_t = torch.from_numpy(yva).long()

    loader_va = DataLoader(
        TensorDataset(Xva_t, yva_t),
        batch_size=hp["batch_size"],
        shuffle=False,
    )

    model = IMUConvNet(n_kelas=n_kelas, hp=hp)
    opt = optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["epochs"], eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])

    best_loss = float("inf")
    best_wts = None
    wait = 0

    for _ in range(hp["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=rng)
        bs = hp["batch_size"]
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb = augment(Xtr_t[idx].clone(), rng, hp)
            yb = ytr_t[idx]
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in loader_va:
                val_loss += criterion(model(xb), yb).item() * len(yb)
        val_loss /= len(yva_t)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_wts = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= hp["patience"]:
                break

    if best_wts is not None:
        model.load_state_dict(best_wts)
    model.eval()

    # Ukur latensi inferensi CPU (ms per sampel) dan ukuran bobot (KB)
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        logits_val = model(Xva_t)
        latensi_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(Xva_t))
        pred_val = logits_val.argmax(1).numpy()
        pred_test = model(torch.from_numpy(Xte).float()).argmax(1).numpy() if final and Xte is not None else None

    n_params = sum(p.numel() for p in model.parameters())
    ukuran_kb = n_params * 4 / 1024.0
    print(f"[CNN seed={seed}] params={n_params:,} (~{ukuran_kb:.1f} KB fp32), latensi={latensi_ms:.3f} ms/sampel")

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
