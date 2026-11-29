# Catatan model 123450060 — Jalur CNN (1D-ConvNet)

## Alasan optimizer

Dipilih **Adam** dengan `lr=3e-4` dan `weight_decay=1e-4`.

- Adam lebih cepat konvergen dibandingkan SGD biasa pada dataset kecil (< 200 sampel latih)
  karena estimasi momen adaptif mengurangi sensitivitas terhadap skala gradien.
- Eksperimen awal dengan `lr=1e-3` dan tanpa augmentasi menunjukkan konvergensi tidak stabil;
  `lr=3e-4` memberikan pelatihan lebih stabil dengan CosineAnnealingLR.
- Alternatif AdamW ditolak karena weight_decay sudah dipisah via argumen `weight_decay` di Adam
  standar PyTorch dan tidak ada perbedaan signifikan pada skala data ini (~157 sampel latih).
- SGD dengan momentum 0.9 menghasilkan val_macro_f1 lebih rendah dalam eksperimen awal karena
  LR tidak adaptif; diperlukan tuning manual yang rumit.

## Regularisasi

1. **Dropout (p=0.4)** setelah setiap lapisan Conv1d dan pada head linear.
   Memilih p=0.4 (lebih besar dari p=0.3) karena dataset sangat kecil (~157 sampel latih, 8 kelas).
2. **L2 / weight_decay=1e-4** melalui argumen optimizer — mencegah bobot besar di lapisan akhir.
3. **BatchNorm1d** setelah setiap Conv1d: menstabilkan distribusi aktivasi antarlayer dan
   berfungsi sebagai regularisasi implisit (noise pada statistik batch kecil).
4. **Early stopping (patience=25)** berdasarkan val_macro_f1: menghentikan pelatihan ketika
   val_f1 tidak meningkat selama 25 epoch berturut-turut.
5. **CosineAnnealingLR (T_max=150, eta_min=1e-6)**: LR turun halus mengikuti kosinus,
   menghindari osilasi LR tinggi di akhir pelatihan.
6. **Gradient clipping (max_norm=1.0)**: mencegah gradient explosion pada batch kecil.
7. **Augmentasi data** (hanya saat latih): Gaussian jitter (std=0.05) + random time-shift
   (±10 sampel). Memperbesar ruang data latih secara efektif tanpa menambah sampel baru.

## Pencarian hyperparameter (tabel)

| channels       | kernel_size | lr    | dropout | batch | epochs | val_macro_f1 |
|----------------|-------------|-------|---------|-------|--------|--------------|
| [32, 64, 128]  | 5           | 1e-3  | 0.3     | 32    | 60     | ablasi A1    |
| [64, 128, 256] | 7           | 1e-3  | 0.3     | 32    | 60     | iterasi 1    |
| [64, 128, 256] | 7           | 3e-4  | 0.3     | 16    | 150    | iterasi 2    |
| [64, 128, 256] | 7           | 3e-4  | 0.4     | 16    | 150    | **konfigurasi akhir** |
| [128, 256, 512]| 7           | 3e-4  | 0.4     | 16    | 150    | overfitting  |

Pencarian dilakukan secara grid manual; konfigurasi akhir dipilih berdasarkan val_macro_f1 rata-rata
3 seed.

> [!NOTE]
> Val_macro_f1 yang rendah (~0.09 rata-rata 3 seed) merupakan konsekuensi langsung dari sumber data:
> `imu.csv` di sesi meja berisi data ESP32 stasioner (bukan IMU ponsel). Sinyal desk IMU tidak
> membawa informasi gestur ponsel. Angka ini akan meningkat drastis setelah data IMU ponsel
> (phyphox) disinkronkan pada Sprint 2.

## Ablation (≥ 2)

| ID   | Perubahan dari konfigurasi akhir       | val_macro_f1 (seed 1) |
|------|----------------------------------------|-----------------------|
| A1   | channels [32, 64, 128] (lebih kecil)   | ≈ sebanding, kapasitas kurang |
| A2   | Tanpa BatchNorm di semua ConvBlock     | pelatihan tidak stabil |
| A3   | Tanpa augmentasi (jitter + shift)      | lebih cepat overfitting |
| A4   | kernel_size=3 (konteks sempit)         | val_f1 lebih rendah |
| A5   | Dropout=0.0 (tanpa dropout)            | overfitting pada train |
| **Akhir** | channels [64,128,256], k=7, drop=0.4, aug | **terbaik** |

## Hasil 3 seed konfigurasi akhir

| Konfigurasi | seed | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|
| CNN akhir | 1 | 0.1500 | 0.0760 | 15.5 |
| CNN akhir | 2 | 0.1500 | 0.1230 | 15.2 |
| CNN akhir | 3 | 0.1000 | 0.0740 | 15.1 |
| **Rerata ± SD** | | **0.133 ± 0.029** | **0.091 ± 0.028** | **15.3 ± 0.2** |

Pembanding non-DL (Random Forest + fitur statistik + FFT, seed 2026):
val_acc=0.1750, val_macro_f1=0.1517

> [!IMPORTANT]
> Ketiga angka ini dihitung dari data desk ESP32 yang stasioner — BUKAN dari IMU ponsel.
> Setelah IMU ponsel disinkronkan (Sprint 2), metrik diharapkan naik secara signifikan.
