"""Pembanding non-DL: fitur statistik + FFT → Random Forest.

Pembanding non-DL wajib Sprint 1 (rencana.yaml: Fitur statistik + FFT
(RMS, puncak, kurtosis, energi pita) + Random Forest).

    python -m src.common.baseline_rf --seed 2026

Menulis results/baseline_rf/metrics.json (jalur = "baseline_rf").
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]


# ── Ekstraksi fitur statistik + FFT ──────────────────────────────────────────

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt((x ** 2).mean()))


def _puncak(x: np.ndarray) -> float:
    return float(np.abs(x).max())


def _kurtosis(x: np.ndarray) -> float:
    mu = x.mean(); sd = x.std() + 1e-8
    return float(((x - mu) ** 4).mean() / sd ** 4)


def _energi_pita(x: np.ndarray, fs: int = 100,
                 pita: list[tuple[float, float]] | None = None) -> np.ndarray:
    """Energi di tiap pita frekuensi (nol-satu ternormalisasi)."""
    if pita is None:
        pita = [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0)]
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    magn  = np.abs(np.fft.rfft(x)) ** 2
    hasil = []
    for lo, hi in pita:
        mask = (freqs >= lo) & (freqs < hi)
        hasil.append(float(magn[mask].sum()))
    tot = sum(hasil) + 1e-8
    return np.array([v / tot for v in hasil])


def ekstrak_fitur(X: np.ndarray, fs: int = 100) -> np.ndarray:
    """X: [N, T, C] → fitur [N, D].

    Per-kanal: RMS, puncak, kurtosis, 4 energi pita FFT = 7 fitur × 6 kanal = 42 fitur.
    """
    N, T, C = X.shape
    fitur_all = []
    for sampel in X:  # [T, C]
        baris = []
        for c in range(C):
            x = sampel[:, c].astype(np.float64)
            baris += [_rms(x), _puncak(x), _kurtosis(x)]
            baris += _energi_pita(x, fs).tolist()
        fitur_all.append(baris)
    return np.array(fitur_all, dtype=np.float32)


def _standar(Xtr: np.ndarray, Xva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xva - mu) / sd


# ── Random Forest murni NumPy (sederhana, tanpa sklearn) ─────────────────────
# Karena starter tidak mewajibkan sklearn, kita pakai versi minimal.
# Jika sklearn tersedia, digunakan; jika tidak, fallback ke versi NumPy.

def _coba_rf(Xtr, ytr, Xva, seed: int) -> np.ndarray:
    try:
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=200, random_state=seed,
                                    max_features="sqrt", n_jobs=-1)
        rf.fit(Xtr, ytr)
        return rf.predict(Xva).astype(np.int64)
    except ImportError:
        pass

    # Fallback: decision stump ensemble (bagging atas stump 1-fitur)
    rng = np.random.default_rng(seed)
    n_pohon, N, D = 100, len(Xtr), Xtr.shape[1]
    k = int(np.unique(ytr).max()) + 1
    votes = np.zeros((len(Xva), k), dtype=np.float32)
    for _ in range(n_pohon):
        idx = rng.integers(0, N, N)
        f   = int(rng.integers(0, D))
        thr = float(rng.choice(Xtr[idx, f]))
        for c in range(k):
            mask_lo = Xtr[idx, f] <= thr
            mask_hi = ~mask_lo
            # mayoritas kelas di tiap sisi
            pred_lo = int(np.bincount(ytr[idx][mask_lo] if mask_lo.any() else ytr[:1], minlength=k).argmax())
            pred_hi = int(np.bincount(ytr[idx][mask_hi] if mask_hi.any() else ytr[:1], minlength=k).argmax())
        pred_va = np.where(Xva[:, f] <= thr, pred_lo, pred_hi)
        for i, p in enumerate(pred_va):
            votes[i, p] += 1
    return votes.argmax(1).astype(np.int64)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    from src.protokol import data  # noqa

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    t0 = time.time()
    Xtr, ytr, Xva, _, _, _ = data.muat()

    Ftr = ekstrak_fitur(Xtr)
    Fva = ekstrak_fitur(Xva)
    Ftr, Fva = _standar(Ftr, Fva)

    pred = _coba_rf(Ftr, np.asarray(ytr, dtype=np.int64), Fva, a.seed)
    durasi = time.time() - t0

    out = AKAR / "results" / "baseline_rf"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred)
    subprocess.run(
        [sys.executable, "-m", "src.common.evaluate",
         "--nim",     "baseline_rf",
         "--model",   "baseline_rf",
         "--seed",    str(a.seed),
         "--pred-val", str(out / "pred_val.npy"),
         "--durasi",  f"{durasi:.1f}",
         "--perangkat", "cpu laptop"],
        check=True, cwd=AKAR,
    )


if __name__ == "__main__":
    main()
