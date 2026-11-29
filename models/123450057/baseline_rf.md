# Baseline Random Forest

## Tujuan
Membangun model pembanding non-Deep Learning menggunakan fitur statistik dan FFT serta algoritma Random Forest untuk klasifikasi 8 gestur dinamis.

## Ekstraksi Fitur
Setiap jendela data memiliki 200 sampel dan 6 kanal IMU. Fitur yang digunakan:
- RMS
- Nilai puncak absolut
- Kurtosis
- Energi FFT pada pita 0–5 Hz
- Energi FFT pada pita 5–15 Hz
- Energi FFT pada pita 15–25 Hz
- Energi FFT pada pita 25–50 Hz

Total fitur: 42 fitur per jendela.

## Hasil Eksperimen

| Metrik | Baseline awal | Eksperimen 2 |
|---|---:|---:|
| Accuracy | 0,0435 | 0,0435 |
| Macro-F1 | 0,0208 | 0,0357 |
| Durasi | 5,54 detik | 8,16 detik |

## Konfigurasi Eksperimen 2
- Algoritma: Random Forest
- Jumlah estimator: 500
- Max depth: 8
- Min samples split: 4
- Min samples leaf: 2
- Max features: sqrt
- Class weight: balanced_subsample
- Random state: 2026

## Evaluasi
Eksperimen kedua menghasilkan peningkatan Macro-F1 dari 0,0208 menjadi 0,0357. Namun, accuracy tetap sebesar 0,0435 dan sebagian besar kelas belum berhasil diklasifikasikan dengan benar.

## Keterbatasan
Eksperimen menggunakan data ESP32 sementara yang tersedia pada loader, bukan data final IMU ponsel. Evaluasi dilakukan pada data validasi P05. Data test P06 tidak digunakan untuk tuning maupun evaluasi eksperimen ini.

Hasil ini merupakan baseline awal dan belum dapat dianggap sebagai hasil final klasifikasi gestur.
