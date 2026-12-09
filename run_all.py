"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan baseline dosen, pembanding non-DL (baseline_rf), dan ``models/<nim>/run.py``
setiap anggota untuk tiap seed, lalu merakit ``reports/hasil_komparasi.md`` (memuat tabel
ringkasan rerata ± simpangan baku lintas seed serta rincian tiap run).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n)
    return mean, std


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    if not a.tanpa_baseline:
        jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])
        jalankan([sys.executable, "-m", "src.common.baseline_rf", "--seed", str(a.seeds[0])])

    anggota = sorted(
        p for p in (AKAR / "models").iterdir()
        if p.is_dir() and (p / "run.py").exists() and p.name != "TEMPLATE"
        and (a.hanya is None or p.name in a.hanya)
    )
    ringkas: dict[str, list[dict]] = {}
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            hasil = json.loads((AKAR / "results" / m.name / "metrics.json").read_text("utf-8"))
            ringkas.setdefault(m.name, []).append(hasil)

    # 1. Tabel Ringkasan (Rerata ± SB lintas seed) — memuat baseline, non-DL, dan 5 jalur DL
    ringkas_baris = [
        "## Ringkasan Komparasi (Rerata ± Simpangan Baku)",
        "",
        "| NIM / Pembanding | Jalur / Model | Jumlah Seed | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) | `test_acc` | Rerata Durasi (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for kode, label in [("baseline", "baseline (MLP dosen)"), ("baseline_rf", "non-DL (Random Forest + FFT)")]:
        p_res = AKAR / "results" / kode / "metrics.json"
        if p_res.exists():
            h = json.loads(p_res.read_text("utf-8"))
            mt = h["metrik"]
            t_str = f"{mt['test_acc']:.4f}" if "test_acc" in mt else "—"
            ringkas_baris.append(
                f"| `{kode}` | {label} | 1 (`seed={h['seed']}`) | {mt['val_acc']:.4f} ± 0.0000 | "
                f"{mt['val_macro_f1']:.4f} ± 0.0000 | {t_str} | {h.get('durasi_detik', 0):.1f} |"
            )

    for nim, daftar in ringkas.items():
        accs = [h["metrik"]["val_acc"] for h in daftar]
        f1s = [h["metrik"]["val_macro_f1"] for h in daftar]
        durs = [float(h.get("durasi_detik", 0)) for h in daftar]
        m_acc, s_acc = _mean_std(accs)
        m_f1, s_f1 = _mean_std(f1s)
        m_dur, _ = _mean_std(durs)
        t_vals = [h["metrik"]["test_acc"] for h in daftar if "test_acc" in h["metrik"]]
        t_str = f"{t_vals[-1]:.4f}" if t_vals else "—"
        ringkas_baris.append(
            f"| `{nim}` | `{daftar[0].get('model', '')}` | {len(daftar)} | "
            f"{m_acc:.4f} ± {s_acc:.4f} | {m_f1:.4f} ± {s_f1:.4f} | {t_str} | {m_dur:.1f} |"
        )

    # 2. Tabel Rincian Per Seed
    baris = [
        "",
        "## Rincian Hasil Per Seed",
        "",
        "| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kode, label in [("baseline", "mlp dosen"), ("baseline_rf", "rf + fft (non-dl)")]:
        p_res = AKAR / "results" / kode / "metrics.json"
        if p_res.exists():
            h = json.loads(p_res.read_text("utf-8"))
            mt = h["metrik"]
            baris.append(
                f"| {kode} | {label} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | "
                f"— | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |"
            )
    for nim, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            baris.append(
                f"| {nim} | {h.get('model', '')} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | "
                f"{mt.get('test_acc', float('nan')):.4f} | {h.get('durasi_detik', 0):.0f} | {h.get('perangkat', '')} |"
            )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text(
        "# Hasil Komparasi Tim 20 — Neuron (dibangkitkan `run_all.py`)\n\n"
        + "\n".join(ringkas_baris)
        + "\n"
        + "\n".join(baris)
        + "\n",
        encoding="utf-8",
    )
    print("tabel komparasi →", out.relative_to(AKAR))


if __name__ == "__main__":
    main()