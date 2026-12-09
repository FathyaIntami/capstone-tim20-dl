"""Eksperimen Ablation & Pencarian Hyperparameter Sprint 2 - Jalur TL (123450095)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402


def imu_ke_spektrogram(X: np.ndarray, mode: str = "6ch_stack", ukuran_img: int = 128) -> torch.Tensor:
    """Konversi sinyal IMU (N, 200, 6) menjadi citra spektrogram (N, 3, H, W)."""
    arr = np.asarray(X, dtype=np.float32)
    t_tensor = torch.from_numpy(arr)  # (N, T, 6)
    _, T, C = t_tensor.shape

    n_fft = min(64, max(8, T))
    hop_length = max(1, n_fft // 8)
    window = torch.hann_window(n_fft)

    def spec_3ch(s3: torch.Tensor) -> torch.Tensor:
        specs = []
        for c in range(3):
            stft = torch.stft(
                s3[:, :, c],
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                return_complex=True,
            )
            specs.append(torch.log1p(torch.abs(stft)))
        return torch.stack(specs, dim=1)  # (N, 3, F, T_frames)

    if mode == "3ch_acc":
        spec = spec_3ch(t_tensor[:, :, :3])
    elif mode == "3ch_gyro":
        spec = spec_3ch(t_tensor[:, :, 3:6])
    else:  # "6ch_stack" (gabungan vertikal Acc + Gyro)
        spec_acc = spec_3ch(t_tensor[:, :, :3])
        spec_gyro = spec_3ch(t_tensor[:, :, 3:6])
        spec = torch.cat([spec_acc, spec_gyro], dim=2)

    spec_resized = F.interpolate(spec, size=(ukuran_img, ukuran_img), mode="bilinear", align_corners=False)
    mean = spec_resized.mean(dim=(2, 3), keepdim=True)
    std = spec_resized.std(dim=(2, 3), keepdim=True) + 1e-6
    return (spec_resized - mean) / std


def bangun_tl(num_classes: int = 8, unfreeze_blocks: int = 2, dropout: float = 0.3, pretrained: bool = True):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    try:
        model = mobilenet_v2(weights=weights)
    except Exception:
        model = mobilenet_v2(weights=None)

    if unfreeze_blocks == 0:
        for p in model.features.parameters():
            p.requires_grad = False
    elif unfreeze_blocks > 0:
        for p in model.features[:-unfreeze_blocks].parameters():
            p.requires_grad = False

    in_fitur = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_fitur, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout * 0.7),
        nn.Linear(128, num_classes),
    )
    return model


def jalankan_tl(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    seed: int = 1,
    mode_spec: str = "6ch_stack",
    ukuran_img: int = 128,
    unfreeze_blocks: int = 2,
    lr: float = 5e-4,
    epochs: int = 25,
    label_smoothing: float = 0.05,
    pretrained: bool = True,
    aug_noise: float = 0.02,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_img = imu_ke_spektrogram(Xtr, mode=mode_spec, ukuran_img=ukuran_img)
    X_val_img = imu_ke_spektrogram(Xva, mode=mode_spec, ukuran_img=ukuran_img)
    y_train_t = torch.tensor(ytr, dtype=torch.long)

    model = bangun_tl(8, unfreeze_blocks=unfreeze_blocks, pretrained=pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    t0 = time.time()
    batch_size = 16
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train_img))
        for i in range(0, len(X_train_img), batch_size):
            idx = perm[i : i + batch_size]
            xb = X_train_img[idx].to(device)
            if aug_noise > 0:
                xb = xb + torch.randn_like(xb) * aug_noise
            yb = y_train_t[idx].to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
        sched.step()

    durasi = time.time() - t0
    model.eval()
    with torch.no_grad():
        pred = model(X_val_img.to(device)).argmax(1).cpu().numpy()

    acc = float(accuracy_score(yva, pred))
    mf1 = float(f1_score(yva, pred, average="macro", zero_division=0))
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "val_acc": round(acc, 4),
        "val_macro_f1": round(mf1, 4),
        "durasi_s": round(durasi, 2),
        "total_params": n_params,
        "trainable_params": n_trainable,
    }


def main():
    print("=== 1. ABLATION MODALITAS: I0 (ESP32) vs I1 (IMU PONSEL) ===")
    Xtr_i0, ytr_i0, Xva_i0, yva_i0, _, _ = data.muat_esp32()
    Xtr_i1, ytr_i1, Xva_i1, yva_i1, _, _ = data.muat()

    res_i0 = jalankan_tl(Xtr_i0, ytr_i0, Xva_i0, yva_i0, seed=1)
    res_i1 = jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1)
    print("I0 (ESP32):", res_i0)
    print("I1 (IMU Ponsel):", res_i1)

    print("\n=== 2. ABLATION GESER LABEL: G0 vs G1 (+1, +2, +3) [RF Sederhana, seed=1] ===")
    hasil_geser = {}
    for s in [0, 1, 2, 3]:
        if s == 0:
            xt, yt, xv, yv = Xtr_i1, ytr_i1, Xva_i1, yva_i1
        else:
            xt, yt = Xtr_i1[s:], ytr_i1[:-s]
            xv, yv = Xva_i1[s:], yva_i1[:-s]
        rf = RandomForestClassifier(n_estimators=100, random_state=1)
        rf.fit(xt.reshape(len(xt), -1), yt)
        p = rf.predict(xv.reshape(len(xv), -1))
        hasil_geser[f"shift_{s}"] = {
            "n_train": len(xt),
            "n_val": len(xv),
            "val_acc": round(float(accuracy_score(yv, p)), 4),
            "val_macro_f1": round(float(f1_score(yv, p, average="macro", zero_division=0)), 4),
        }
        print(f"Shift +{s}:", hasil_geser[f"shift_{s}"])

    print("\n=== 3. ABLATION SPLIT: S0 (ACAK CONTOH) vs S1 (LOPO PARTISIPAN) ===")
    X_all = np.concatenate([Xtr_i1, Xva_i1], axis=0)
    y_all = np.concatenate([ytr_i1, yva_i1], axis=0)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=1)
    for tr_i, va_i in sss.split(X_all, y_all):
        res_s0 = jalankan_tl(X_all[tr_i], y_all[tr_i], X_all[va_i], y_all[va_i], seed=1)
    print("S0 (Acak 80/20):", res_s0)
    print("S1 (LOPO P05)  :", res_i1)

    print("\n=== 4. VARIASI ARSITEKTUR & HYPERPARAMETER TL (seed=1) ===")
    varian = {
        "T1_akhir_6ch_unfreeze2": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="6ch_stack", unfreeze_blocks=2, lr=5e-4, epochs=25),
        "T2_sprint1_3ch_acc_frozen": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="3ch_acc", ukuran_img=64, unfreeze_blocks=0, lr=1e-3, epochs=5, label_smoothing=0.0, aug_noise=0.0),
        "T3_3ch_gyro_unfreeze2": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="3ch_gyro", unfreeze_blocks=2, lr=5e-4, epochs=25),
        "T4_6ch_frozen_all": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="6ch_stack", unfreeze_blocks=0, lr=5e-4, epochs=25),
        "T5_6ch_from_scratch": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="6ch_stack", unfreeze_blocks=2, lr=5e-4, epochs=25, pretrained=False),
        "H1_lr_1e-3": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="6ch_stack", unfreeze_blocks=2, lr=1e-3, epochs=25),
        "H2_lr_2e-4_ep35": jalankan_tl(Xtr_i1, ytr_i1, Xva_i1, yva_i1, seed=1, mode_spec="6ch_stack", unfreeze_blocks=2, lr=2e-4, epochs=35),
    }
    for k, v in varian.items():
        print(f"{k:<26}: {v}")

    ringkasan = {
        "modalitas": {"I0": res_i0, "I1": res_i1},
        "geser": hasil_geser,
        "split": {"S0": res_s0, "S1": res_i1},
        "varian_tl": varian,
    }
    out_path = Path(__file__).resolve().parent / "ablation_hasil.json"
    out_path.write_text(json.dumps(ringkasan, indent=2), encoding="utf-8")
    print(f"\nRingkasan tersimpan di {out_path}")


if __name__ == "__main__":
    main()