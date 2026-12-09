# AI_LOG — Tim 20 (Neuron)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-28 | 123450022 | Antigravity | kerangka RNN (`models/123450022/run.py`), catatan model, dan laporan awal | menyesuaikan bentuk tensor untuk simulasi `(N, 16)` sekaligus IMU `(N, T, 6)`, membatasi normalisasi hanya dari data latih, serta memverifikasi output prediksi via `evaluate.nilai` |
| 2026-11-29 | 123450023 | ChatGPT | Implementasi DataLoader dan pengujian Transformer seed 1 menggunakan data ESP32 sementara | Memeriksa kriteria kualitas data, memahami deduplikasi timestamp, resampling 100 Hz, pembagian data per partisipan, dan normalisasi train-only. Hasil validasi diperiksa secara mandiri. Data ESP32 bukan IMU ponsel sehingga hasil hanya untuk pengujian pipeline. |
| 2026-11-29 | 123450095 | Gemini | Debugging penyesuaian kontrak input manifest dan evaluasi model Transfer Learning (MobileNetV2 STFT) seed 1 pada data sesi sementara | Menyesuaikan penamaan file manifest lokal (`sesi-manifest.json`), memverifikasi kesesuaian `data_hash` dengan MANIFEST tim, serta merangkum analisis keterbatasan sensor ESP32 stasioner pada `catatan.md`. |
| 2026-12-09 | 123450022 | Antigravity | Penyempurnaan RNN Sprint 2 (`models/123450022/run.py`), skrip `ablation_sprint2.py`, serta pembaruan `catatan.md` dan laporan (`#23`) | Menghapus normalisasi ganda yang redundan, mengaktifkan `JUMLAH_KELAS_TARGET = 8`, menambahkan `label_smoothing=0.1` + `CosineAnnealingLR` + *jitter*, menyusun 4 ablasi (`I0/I1`, `G0/G1`, `S0/S1`, `M1-M5`), serta menjalankan dan memverifikasi langsung 3 seed (`1, 2, 3`) dan `results/123450022/metrics.json`. |
| 2026-12-09 | 123450022 | Antigravity | Skrip ekspor & inferensi Purwarupa B-min (`purwarupa/ekspor_bmin.py`, `purwarupa/inferensi.py`) serta dokumentasi di `README.md` & `reports/tim.md` (`#28`) | Mengganti ekspor ONNX (karena paket `onnx` tidak terpasang) ke artefak `joblib` murni NumPy, menambahkan pemeriksaan diagnostik Status L3, mengukur ukuran (`141,44 KB`) dan latensi CPU (`0,0062 ms/sampel`), serta mengambil 5 contoh inferensi validasi `P05`. |
| 2026-12-09 | 123450022 | Antigravity | Pra-pemrosesan arsip `phyphox` 8 Des (`proses_imu_ponsel.py`) serta integrasi ke `ablation_sprint2.py` (`I1`) & `purwarupa/inferensi.py` | Menyelaraskan `Accelerometer.csv` + `Gyroscope.csv` ke grid 100 Hz 6-kanal (`78.386` baris, `391` jendela `200x6`) tanpa membuat label palsu karena `label.csv` 8 Des belum tersedia. |
