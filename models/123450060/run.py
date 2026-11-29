"""Model CNN 1-D untuk kasus Gestur Dinamis IMU ponsel — NIM 123450060, jalur 'cnn'.

Arsitektur: 3 blok Conv1d → BatchNorm → GELU → MaxPool, diikuti Global Average Pooling
dan head klasifikasi Linear. Cocok untuk sinyal deret waktu (IMU 6 kanal, 200 langkah).
Augmentasi: jitter Gaussian + time-shift kecil meningkatkan generalisasi pada dataset kecil.

Jalankan:
    python models/123450060/run.py --seed 1
    python models/123450060/run.py --seed 2
    python models/123450060/run.py --seed 3
    python models/123450060/run.py --seed 1 --final   # sprint terakhir, sekali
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

NIM   = "123450060"
JALUR = "cnn"

# ── Hiperparameter (konfigurasi akhir setelah tuning) ─────────────────────────
# Pemilihan optimizer: Adam lebih cepat konvergen dan bekerja baik untuk sinyal
# IMU pendek dibandingkan SGD biasa (lihat catatan.md § Alasan optimizer).
HYPERPARAMS = dict(
    lr           = 3e-4,     # learning rate Adam (diturunkan dari 1e-3 → lebih stabil)
    weight_decay = 1e-4,     # regularisasi L2
    batch_size   = 16,       # batch kecil karena dataset kecil (~157 sampel latih)
    epochs       = 150,
    dropout      = 0.4,
    channels     = [64, 128, 256],
    kernel_size  = 7,
    patience     = 25,       # early stopping — lebih sabar karena dataset kecil
    # augmentasi data (hanya saat latih)
    jitter_std   = 0.05,     # gaussian noise std
    shift_max    = 10,       # max time-shift (sampel)
)


# ── Augmentasi ────────────────────────────────────────────────────────────────

def augment(X: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Jitter Gaussian + random time-shift untuk input [B, T, C]."""
    # Gaussian jitter
    noise = torch.zeros_like(X).normal_(std=HYPERPARAMS["jitter_std"], generator=rng)
    X = X + noise
    # Random time-shift: geser sepanjang dimensi waktu, isi ujung dengan 0
    shift = int(torch.randint(-HYPERPARAMS["shift_max"],
                               HYPERPARAMS["shift_max"] + 1, (1,), generator=rng).item())
    if shift != 0:
        X = torch.roll(X, shifts=shift, dims=1)
        if shift > 0:
            X[:, :shift, :] = 0.0
        else:
            X[:, shift:, :] = 0.0
    return X


# ── Arsitektur ────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv1d → BatchNorm → GELU → Dropout → MaxPool."""

    def __init__(self, c_in: int, c_out: int, k: int = 7, drop: float = 0.4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c_out),
            nn.GELU(),
            nn.Dropout(drop),
            nn.MaxPool1d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IMUConvNet(nn.Module):
    """CNN 1D untuk deret waktu IMU 6 kanal → 8 kelas gestur."""

    def __init__(self, n_kelas: int = 8, hp: dict | None = None) -> None:
        super().__init__()
        hp = hp or HYPERPARAMS
        channels = hp["channels"]
        k        = hp["kernel_size"]
        drop     = hp["dropout"]
        self.blok = nn.Sequential(
            ConvBlock(6, channels[0], k, drop),
            ConvBlock(channels[0], channels[1], k, drop),
            ConvBlock(channels[1], channels[2], k, drop),
        )
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[2], 128),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] → transpose → [B, C, T]
        x = x.permute(0, 2, 1)
        x = self.blok(x)
        x = self.gap(x)
        return self.head(x)


# ── Pelatihan ─────────────────────────────────────────────────────────────────

def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih CNN dan kembalikan (pred_val, pred_test|None)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = torch.Generator()
    rng.manual_seed(seed)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    n_kelas = int(np.max(np.concatenate([ytr, yva]))) + 1

    Xtr_t = torch.from_numpy(Xtr).float()
    ytr_t = torch.from_numpy(ytr).long()
    Xva_t = torch.from_numpy(Xva).float()
    yva_t = torch.from_numpy(yva).long()

    # DataLoader tanpa shuffle — kita akan acak manual agar bisa augmentasi
    loader_va = DataLoader(
        TensorDataset(Xva_t, yva_t),
        batch_size=HYPERPARAMS["batch_size"], shuffle=False,
    )

    model = IMUConvNet(n_kelas=n_kelas)
    opt   = optim.Adam(
        model.parameters(),
        lr=HYPERPARAMS["lr"],
        weight_decay=HYPERPARAMS["weight_decay"],
    )
    sched     = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=HYPERPARAMS["epochs"], eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_f1   = -1.0
    best_wts  = None
    wait      = 0

    for epoch in range(HYPERPARAMS["epochs"]):
        # ── latih dengan augmentasi ──
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=rng)
        bs   = HYPERPARAMS["batch_size"]
        for i in range(0, len(perm), bs):
            idx = perm[i: i + bs]
            xb  = augment(Xtr_t[idx].clone(), rng)
            yb  = ytr_t[idx]
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # gradient clipping
            opt.step()
        sched.step()

        # ── evaluasi validasi ──
        model.eval()
        preds, benar = [], []
        with torch.no_grad():
            for xb, yb in loader_va:
                preds.append(model(xb).argmax(1))
                benar.append(yb)
        pred_va = torch.cat(preds).numpy()
        y_va    = torch.cat(benar).numpy()

        f1_kelas = []
        for c in range(n_kelas):
            tp = int(((pred_va == c) & (y_va == c)).sum())
            fp = int(((pred_va == c) & (y_va != c)).sum())
            fn = int(((pred_va != c) & (y_va == c)).sum())
            f1_kelas.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        val_f1 = float(np.mean(f1_kelas))

        if val_f1 > best_f1:
            best_f1  = val_f1
            best_wts = {k: v.clone() for k, v in model.state_dict().items()}
            wait     = 0
        else:
            wait += 1
            if wait >= HYPERPARAMS["patience"]:
                break

    # muat bobot terbaik
    if best_wts is not None:
        model.load_state_dict(best_wts)
    model.eval()

    with torch.no_grad():
        pred_val = model(Xva_t).argmax(1).numpy()
        if final and Xte is not None:
            Xte_t     = torch.from_numpy(Xte).float()
            pred_test = model(Xte_t).argmax(1).numpy()
        else:
            pred_test = None

    return pred_val, pred_test


# ── Titik masuk ───────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed",      type=int, required=True)
    ap.add_argument("--final",     action="store_true",
                    help="sprint terakhir: evaluasi data uji sekali")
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
        "--nim",        NIM,
        "--model",      JALUR,
        "--seed",       str(a.seed),
        "--pred-val",   str(out / "pred_val.npy"),
        "--durasi",     f"{durasi:.1f}",
        "--perangkat",  a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
