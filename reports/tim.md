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
- **Artefak Purwarupa B-min (`#28`)**: Jalur **`ae` (`123450057`, seed 1)** diekspor ke `purwarupa/model_bmin.joblib` dan dijalankan lewat `purwarupa/inferensi.py`.
  - **Alasan pemilihan (akurasi + ukuran + latensi)**: Pada data sesi 24 Nov 2026 apa adanya, `ae` memperoleh skor validasi tertinggi (`val_acc = 0.2609`, `val_macro_f1 = 0.2068`) sekaligus ukuran artefak terkecil (**`141,44 KB`**) dan latensi inferensi CPU tercepat (**`0,0062 ms/sampel`**), jauh lebih ringan daripada `rnn` (`409,0 KB`, `4,62 ms/sampel`) maupun `cnn` (`3.788,8 KB`, `0,58 ms/sampel`).
  - **Batas berlaku (Status L3)**: Karena `data/imu.csv` berasal dari ESP32 stasioner (`0` berkas `imu-P0x.csv` ponsel) dan skor seluruh jalur masih berkisar di tebakan acak (`1/8 = 0,125`), artefak B-min ini belum layak dipakai untuk kendali aktuator Meja 5 Volt nyata. Jika data `imu-P0x.csv` ponsel tersedia pada tahap lanjut, kandidat utama yang direkomendasikan adalah jalur deret waktu **`rnn`** (`BiGRU` / `UniGRU`) atau **`cnn` 1-D**.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Vany Salsabila Putri | 123450022 | `rnn` | Reproduksi dan Demo (`#28` B-min) | Jalur RNN (`#23`), Purwarupa B-min (`#28`) & panduan reproduksi (`README.md`) |

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
