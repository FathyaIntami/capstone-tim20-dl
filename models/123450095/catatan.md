# Catatan Model — 123450095 (Jalur Transfer Learning / TL)

- **Jalur:** `tl` (Transfer Learning)
- **Arsitektur:** Spektrogram STFT 3-kanal $\rightarrow$ **MobileNetV2 pralatih** (`ImageNet` weights) dengan lapisan ekstraktor fitur dibekukan (*frozen backbone*) dan lapisan klasifikasi disesuaikan menjadi **8 kelas gestur dinamis** sesuai `rencana/t20-gestur-imu.yaml`.
- **Masukan:** Sinyal IMU ponsel 100 Hz selama 3 detik (`300 x 6`), ditransformasikan menjadi log-spektrogram 2D via `torch.stft` dan di-resize ke citra 3-kanal.
- **Optimizer:** `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) untuk mempercepat konvergensi saat melatih lapisan klasifikasi (*classifier head*) di atas fitur pralatih.

## Catatan Data Sesi Sementara (Sprint 1)
- Pelatihan Sprint 1 dijalankan menggunakan data sementara sesi `sesi-20261124-102721` (`data_hash`: `b3866322255e51c44021e9ef74d84b2f`, 171 kondisi lolos: 118 train, 23 validasi, 30 test).
- **Keterbatasan yang dicatat:** Sumber data berasal dari satu kanal sensor ESP32 stasioner (~500 Hz nominal dengan ketidakteraturan timestamp dan 40 kondisi di bawah 1.000 sampel), bukan dari IMU ponsel per partisipan pada 100 Hz sebagaimana rancangan awal.
- Hasil metrik (`val_acc`: 0.130435, `val_macro_f1`: 0.181548) digunakan untuk memverifikasi alur end-to-end pipeline Transfer Learning dan komparasi Sprint 1 sebelum pengambilan data primer pada sesi uji purwarupa.