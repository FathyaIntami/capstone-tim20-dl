# Eksperimen Baseline Random Forest

**Pemilik:** 123450057  
**Model:** Random Forest  
**Seed:** 2026  
**Status:** Uji pipeline sementara

## 1. Tujuan

Membangun model pembanding non-deep learning untuk klasifikasi delapan jenis gestur dinamis menggunakan fitur statistik dan Fast Fourier Transform (FFT).

## 2. Ekstraksi Fitur

Data masukan terdiri dari enam kanal IMU: ax, ay, az, gx, gy, dan gz.

Setiap kanal menghasilkan tujuh fitur:
- RMS
- Nilai puncak absolut
- Kurtosis
- Energi FFT pada pita 00-5 Hz
- Energi FFT pada pita 50-5 Hz
- Energi FFT pada pita 150-5 Hz
- Energi FFT pada pita 25-50 Hz

Total fitur: 6 kanal x 7 fitur = 42 fitur per jendela.

## 3. Konfigurasi Model

- Algoritma: Random Forest Classifier
- Jumlah pohon: 300
- Random state: 2026
- Class weight: balanced
- Jumlah pekerjaan paralel: -1

## 4. Hasil Uji Pipeline

Data yang digunakan masih merupakan data ESP32 stasioner untuk pengujian sementara pipeline.

| Komponen | Hasil |
|---|---:|
| Data train | 118 |
| Data validasi | 23 |
| Data test tersedia | 30 |
| Accuracy validasi | 0.043478 |
| Macro-F1 validasi | 0.020833 |
| Jumlah fitur | 42 |
| Durasi eksekusi | 5.54 detik |

Validasi sementara hanya berasal dari partisipan P05.

## 5. Berkas Hasil

- `results/baseline/metrics.json`
- `results/baseline/per_participant_metrics.json`
- `results/baseline/pred_val.npy`

## 6. Keterbatasan

Eksperimen ini belum menjadi hasil baseline final karena data yang digunakan berasal dari ESP32 stasioner, bukan IMU ponsel peserta sesuai protokol kasus tim.

Evaluasi F1 per partisipan baru tersedia untuk P05. Evaluasi final perlu dilakukan kembali menggunakan data IMU ponsel yang telah disinkronkan, split resmi protokol, dan evaluasi seluruh partisipan sesuai ketentuan tim.

Data test belum dievaluasi.

