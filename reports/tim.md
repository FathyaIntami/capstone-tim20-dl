# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi lima model (+ baseline): val_acc dan val_macro_f1 rerata ± sb dari 3 seed,
jumlah parameter, durasi, test_acc (sekali). Satu analisis kesalahan per model (kelas yang
sering tertukar).

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
- **Artefak Purwarupa B-min (`#28`)**: Jalur **`rnn` (`123450022`, BiGRU `h=32, lr=3e-4`, seed 1)** diekspor ke `purwarupa/model_bmin.joblib` dan dijalankan lewat `purwarupa/inferensi.py`.
  - **Alasan pemilihan (akurasi + ukuran + latensi)**: Pada `data/imu_ponsel_windows.npz` (`n_val = 40`), `rnn` (`seed 1`) memperoleh skor validasi DL tertinggi (`val_acc = 0.2750`, `val_macro_f1 = 0.2495`, rerata 3 seed `0.1667 ± 0.0773 / 0.1459 ± 0.0739`), mengungguli `baseline_rf` (`0.1750 / 0.1710`), `trf` (`0.1500 / 0.1484`), dan `ae` (`0.1000 / 0.0542`), dengan ukuran artefak ringan (**`103,04 KB`**) dan latensi CPU **`4,05 ms/sampel`**.
  - **Batas berlaku & provenance**: Karena `data/imu_ponsel_windows.npz` (rekaman 8 Des 2026) dipangkas secara simetris tanpa penanda sinkronisasi independen dan varians antar-seed masih tinggi, artefak B-min ini belum layak dipakai untuk kendali aktuator Meja 5 Volt nyata sebelum sinkronisasi waktu terverifikasi.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Vany Salsabila Putri | 123450022 | `rnn` | Reproduksi dan Demo (`#28` B-min) | Jalur RNN (`#23`), Purwarupa B-min (`#28`) & panduan reproduksi (`README.md`) |

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
