# Catatan Model 123450022 (Jalur RNN — Bidirectional GRU)

- **Jalur:** `rnn`
- **Arsitektur:** `nn.GRU` 2 lapis *bidirectional* (`hidden_size=64`) dengan penggabungan *mean pooling* dan *max pooling* pada dimensi waktu, diikuti `LayerNorm`, `Dropout(0.25)`, dan `Linear` menuju kelas gestur dinamis sesuai `rencana/t20-gestur-imu.yaml`.
- **Masukan:** Mendukung data simulasi sementara `(N, 16)` maupun sinyal IMU ponsel 100 Hz berdurasi 3 detik (`300 x 6` atau `200 x 6` setelah membuang 1 detik awal), dengan normalisasi per kanal yang dihitung hanya dari data latih.

## Alasan optimizer
`AdamW` (`lr=1e-3`, `weight_decay=1e-4`) dipilih karena adaptif terhadap gradien sekuens berulang (GRU) sekaligus memisahkan *weight decay* untuk menjaga generalisasi pada ukuran dataset terbatas.

## Regularisasi
- *Dropout* antar lapis GRU (`0.2`) dan pada kepala klasifikasi (`0.25`).
- `weight_decay=1e-4` pada `AdamW` dan `LayerNorm` sebelum lapisan klasifikasi.
- *Gradient clipping* (`max_norm=1.0`) untuk mencegah *exploding gradients*.

## Hasil Sprint 1 (Data Sesi 24 Nov 2026 — ESP32 Stasioner Sementara)
- **Perintah**: `python3 models/123450022/run.py --seed 1`
- **Split (`src.protokol.data.muat()`)**: 171 kondisi lolos (`Train: 118` P01–P04, `Validasi: 23` P05, `Test: 30` P06; `200 x 6` @ 100 Hz).
- **Hasil `results/123450022/metrics.json`**: `val_acc = 0.173913`, `val_macro_f1 = 0.095635`, `durasi_detik = 11.2`, `data_hash = b3866322255e51c44021e9ef74d84b2f`.
- **Perbandingan terhadap baseline non-DL**: Lebih tinggi dibanding `results/baseline/metrics.json` (`val_acc = 0.043478`, `val_macro_f1 = 0.020833`) dan setara dalam `val_acc` namun sedikit di bawah `val_macro_f1` dibanding eksperimen ke-2 RF pada `results/baseline_rf/metrics.json` (`val_acc = 0.173913`, `val_macro_f1 = 0.112419`).
- **Catatan keterbatasan**: Seperti tercatat di `data/CATATAN-SESI.md`, sinyal `imu.csv` berasal dari ESP32 stasioner (bukan IMU ponsel peserta), sehingga evaluasi ini digunakan untuk verifikasi pipeline Sprint 1.

## Pencarian hyperparameter (tabel)
*(Diisi pada Sprint 2 saat pelatihan dan tuning pada data final).*

## Ablation (>= 2)
*(Diisi pada Sprint 2: mis. GRU vs LSTM, unidir vs bidir, atau pooling rata-rata vs akhir).*

## Hasil 3 seed konfigurasi akhir
*(Diisi pada Sprint 2 setelah protokol data final dibekukan).*
