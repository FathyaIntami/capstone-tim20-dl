"""Jalur Transfer Learning (TL) - Spektrogram 6-Kanal IMU ke MobileNetV2 Pralatih (Sprint 2).

    python models/123450095/run.py --seed 1 [--final]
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
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name
JALUR = "tl"
JUMLAH_KELAS = 8  # 8 gestur dinamis sesuai rencana/t20-gestur-imu.yaml


def imu_ke_spektrogram_tensor(X: np.ndarray, ukuran_img: int = 128):
    """Konversi sinyal deret waktu IMU 6-kanal (Acc + Gyro) menjadi citra spektrogram (N, 3, H, W)."""
    import torch
    import torch.nn.functional as F

    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] % 6 == 0 and arr.shape[1] >= 60:
            arr = arr.reshape(len(arr), -1, 6)
        else:
            arr = arr[:, :, None]

    # Bentuk standar (N, T, C)
    if arr.ndim == 3 and arr.shape[1] < arr.shape[2]:
        arr = np.transpose(arr, (0, 2, 1))

    _, T, C = arr.shape
    t_tensor = torch.from_numpy(arr)

    n_fft = min(64, max(8, T))
    hop_length = max(1, n_fft // 8)
    window = torch.hann_window(n_fft)

    def buat_spec_3ch(sinyal_3: torch.Tensor) -> torch.Tensor:
        kanal_spec = []
        for c in range(3):
            stft = torch.stft(
                sinyal_3[:, :, c],
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                return_complex=True,
            )
            mag = torch.log1p(torch.abs(stft))
            kanal_spec.append(mag)
        return torch.stack(kanal_spec, dim=1)  # (N, 3, F, T_frames)

    if C >= 6:
        # Gabungkan vertikal spektrum Akselerometer (atas) dan Giroskop (bawah)
        spec_acc = buat_spec_3ch(t_tensor[:, :, :3])
        spec_gyro = buat_spec_3ch(t_tensor[:, :, 3:6])
        spec = torch.cat([spec_acc, spec_gyro], dim=2)  # (N, 3, 2*F, T_frames)
    elif C >= 3:
        spec = buat_spec_3ch(t_tensor[:, :, :3])
    else:
        spec = buat_spec_3ch(t_tensor.repeat(1, 1, 3)[:, :, :3])

    spec_resized = F.interpolate(
        spec,
        size=(ukuran_img, ukuran_img),
        mode="bilinear",
        align_corners=False,
    )

    mean = spec_resized.mean(dim=(2, 3), keepdim=True)
    std = spec_resized.std(dim=(2, 3), keepdim=True) + 1e-6
    return (spec_resized - mean) / std


def bangun_model_tl(jumlah_kelas: int):
    """Bangun MobileNetV2 pralatih dengan fine-tuning 2 blok terakhir & kepala klasifikasi 8 kelas."""
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    try:
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    except Exception:
        model = mobilenet_v2(weights=None)

    # Bekukan blok ekstraktor fitur awal; buka 2 blok terakhir untuk adaptasi domain spektrogram
    for param in model.features[:-2].parameters():
        param.requires_grad = False

    in_fitur = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_fitur, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(128, jumlah_kelas),
    )
    return model


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Konversi IMU 6-kanal -> Spektrogram, latih MobileNetV2 pralatih, dan kembalikan prediksi."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    X_train = imu_ke_spektrogram_tensor(Xtr, ukuran_img=128)
    y_train = torch.tensor(np.asarray(ytr), dtype=torch.long)
    X_val = imu_ke_spektrogram_tensor(Xva, ukuran_img=128)

    num_classes = max(JUMLAH_KELAS, int(y_train.max().item()) + 1)
    model = bangun_model_tl(num_classes).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=5e-4, weight_decay=1e-4)
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    batch_size = 16
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            xb = X_train[idx].to(device)
            xb = xb + torch.randn_like(xb) * 0.02
            yb = y_train[idx].to(device)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            opt.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        pred_val = model(X_val.to(device)).argmax(1).cpu().numpy()
        if final and Xte is not None:
            X_test = imu_ke_spektrogram_tensor(Xte, ukuran_img=128)
            pred_test = model(X_test.to(device)).argmax(1).cpu().numpy()
        else:
            pred_test = None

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