# Hasil Komparasi Tim 20 — Neuron (dibangkitkan `run_all.py`)

## Ringkasan Komparasi (Rerata ± Simpangan Baku)

| NIM / Pembanding | Jalur / Model | Jumlah Seed | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) | `test_acc` | Rerata Durasi (s) |
|---|---|---|---|---|---|---|
| `baseline` | baseline (MLP dosen) | 1 (`seed=1`) | 0.1500 ± 0.0000 | 0.1415 ± 0.0000 | — | 0.1 |
| `baseline_rf` | non-DL (Random Forest + FFT) | 1 (`seed=1`) | 0.2000 ± 0.0000 | 0.1749 ± 0.0000 | — | 2.3 |
| `123450022` | `rnn` | 3 | 0.1667 ± 0.0773 | 0.1459 ± 0.0739 | — | 77.1 |
| `123450023` | `trf` | 3 | 0.1000 ± 0.0354 | 0.0893 ± 0.0424 | — | 50.4 |
| `123450057` | `ae` | 3 | 0.1167 ± 0.0118 | 0.0722 ± 0.0200 | — | 2.3 |
| `123450060` | `cnn` | 3 | 0.1167 ± 0.0118 | 0.0382 ± 0.0143 | — | 33.1 |
| `123450095` | `tl` | 3 | 0.1417 ± 0.0236 | 0.0882 ± 0.0041 | — | 45.2 |

## Rincian Hasil Per Seed

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1500 | 0.1415 | — | 0 | cpu laptop |
| baseline_rf | rf + fft (non-dl) | 1 | 0.2000 | 0.1749 | — | 2 | cpu laptop |
| 123450022 | rnn | 1 | 0.2750 | 0.2495 | nan | 78 | cpu laptop |
| 123450022 | rnn | 2 | 0.1250 | 0.1056 | nan | 75 | cpu laptop |
| 123450022 | rnn | 3 | 0.1000 | 0.0826 | nan | 78 | cpu laptop |
| 123450023 | trf | 1 | 0.1500 | 0.1484 | nan | 48 | cpu laptop |
| 123450023 | trf | 2 | 0.0750 | 0.0512 | nan | 48 | cpu laptop |
| 123450023 | trf | 3 | 0.0750 | 0.0684 | nan | 55 | cpu laptop |
| 123450057 | ae | 1 | 0.1000 | 0.0542 | nan | 3 | cpu laptop |
| 123450057 | ae | 2 | 0.1250 | 0.1001 | nan | 2 | cpu laptop |
| 123450057 | ae | 3 | 0.1250 | 0.0622 | nan | 2 | cpu laptop |
| 123450060 | cnn | 1 | 0.1250 | 0.0284 | nan | 27 | cpu laptop |
| 123450060 | cnn | 2 | 0.1000 | 0.0584 | nan | 33 | cpu laptop |
| 123450060 | cnn | 3 | 0.1250 | 0.0278 | nan | 39 | cpu laptop |
| 123450095 | tl | 1 | 0.1250 | 0.0884 | nan | 45 | cpu laptop |
| 123450095 | tl | 2 | 0.1750 | 0.0931 | nan | 45 | cpu laptop |
| 123450095 | tl | 3 | 0.1250 | 0.0830 | nan | 45 | cpu laptop |
