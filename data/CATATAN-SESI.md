# CATATAN SESI DATA — TIM 20

## 1. Identitas Sesi

- **Tanggal sesi:** 24 November 2026
- **Waktu sesi:** 10.27–10.46 WIB
- **Folder sumber:** `sesi-20261124-102721`
- **Arsip sumber:** `tim20_sesi-20261124-102721.tar.gz`
- **Tim:** 20
- **Status sesi:** Selesai
- **Jumlah kondisi pada riwayat sesi:** 240/240
- **Jumlah partisipan:** 6 (P01–P06)

Berkas sesi yang tercantum dalam manifest asli:
`imu.csv`, `label.csv`, `aktuator.csv`, `daya.csv`, `digital.csv`, `lingkungan.csv`, `log.txt`, dan `rencana.yaml`.

## 2. Pemeriksaan Jumlah Kondisi

Rencana pengumpulan data:
- 8 jenis gestur.
- 5 ulangan setiap gestur.
- 40 kondisi per partisipan.
- 6 partisipan.
- Total target: 240 kondisi.

Hasil pemeriksaan `label.csv`:
- Total 240 kondisi.
- Setiap partisipan memiliki 40 kondisi.
- Setiap partisipan memiliki 8 jenis gestur dengan 5 ulangan per gestur.

**Kesimpulan:** Jumlah kondisi sesuai dengan rencana pengumpulan data.

## 3. Pemeriksaan Data IMU

Hasil pemeriksaan `imu.csv`:
- Jumlah baris: 426.280.
- Jumlah kolom: 9.
- Kolom sensor: `ax`, `ay`, `az`, `gx`, `gy`, dan `gz`.
- Sumber sensor yang tercatat: satu identitas kanal, yaitu `k`.
- Berkas IMU yang tersedia: satu berkas gabungan `imu.csv`.
- Tidak ditemukan pemetaan eksplisit antara kanal IMU dan masing-masing partisipan di dalam berkas tersebut.

Terdapat ketidaksesuaian sumber sensor: rencana eksperimen menyebut IMU ponsel dengan target 100 Hz, sedangkan data yang diperiksa berasal dari ESP32 stasioner.

### 3.1 Pemeriksaan frekuensi sampling

Berdasarkan timestamp:
- Median interval `t_host`: sekitar 2 ms.
- Median interval `t_esp_ms`: 2 ms.
- Estimasi frekuensi sampling nominal berdasarkan median interval: sekitar 500 Hz.
- Terdapat 1.546 timestamp duplikat.
- Terdapat interval tidak positif pada kedua timestamp.
- Interval maksimum mencapai sekitar 4.150 ms.

Dengan demikian, interval sampling tidak sepenuhnya teratur. Estimasi 500 Hz merupakan frekuensi nominal berdasarkan median interval, bukan jaminan bahwa seluruh data direkam secara konsisten pada frekuensi tersebut.

**Resampling ke 100 Hz belum dilakukan.** Data tidak langsung diresampling karena sumber sensor belum sesuai dengan rancangan masukan model dan kontinuitas timestamp masih perlu ditangani.

### 3.2 Pemeriksaan jumlah sampel per kondisi

Hasil pemotongan berdasarkan interval waktu pada `label.csv`:
- Jumlah kondisi: 240.
- Jumlah sampel minimum: 54.
- Median jumlah sampel: 1.200.
- Rata-rata jumlah sampel: 1.114,05.
- Jumlah sampel maksimum: 1.209.
- Kondisi dengan jumlah sampel kurang dari 1.000: 40.

Sebanyak 40 kondisi ditandai untuk pemeriksaan lebih lanjut karena jumlah sampelnya lebih rendah dari 1.000. Beberapa kondisi juga memiliki celah timestamp yang besar, sedangkan beberapa kondisi dengan jumlah sampel rendah tidak menunjukkan celah besar berdasarkan pemeriksaan interval berurutan.

Penyebab ketidaklengkapan sampel belum dapat dipastikan.

## 4. Pemeriksaan Penanda dan Sinkronisasi

Hasil pemeriksaan:
- `digital.csv` hanya berisi header tanpa rekaman data.
- `aktuator.csv` berisi catatan status aktuator, tetapi belum memberikan bukti langsung mengenai dua lonjakan penanda sinkronisasi.
- `log.txt` mencatat sinkronisasi jam ESP32 melalui Wi-Fi.
- Dua lonjakan penanda pada awal berkas IMU belum berhasil diverifikasi.
- Kecocokan penanda dengan citra kamera belum berhasil diverifikasi.

Terdapat ketidaksesuaian informasi kamera: konfigurasi `rencana.yaml` menyatakan kamera dan audio tidak aktif, sedangkan `log.txt` mencatat rekaman web tim mulai berjalan. Belum tersedia bukti citra historis yang dapat digunakan untuk memastikan dua penanda pada kamera.

**Kesimpulan:** Pemeriksaan penanda dan sinkronisasi belum dapat dinyatakan lolos.

## 5. Pemeriksaan Integritas Berkas

Delapan berkas diperiksa menggunakan SHA-256 terhadap nilai pada `manifest.json` asli.

Hasil:
- 7 dari 8 berkas memiliki SHA-256 yang cocok.
- `log.txt` tidak cocok dengan manifest.

Rincian `log.txt`:
- Ukuran pada manifest: 2.739 byte.
- Ukuran aktual: 2.842 byte.
- SHA-256 pada manifest: `9482cdb82333633ba30e3d597f4df2260d803d63fa9c6628b6ca64f5568d313f`
- SHA-256 aktual: `6979ba1a85cbe6e3d33564022e7d6535de511637b0e7f45c330b9d2dae298a7b`

Berkas `log.txt` dipertahankan tanpa perubahan. Ketidaksesuaian ini dicatat sebagai masalah integritas yang perlu dikonfirmasi kepada pengelola meja.

## 6. Kondisi yang Dikeluarkan

Belum ada kondisi yang secara resmi dikeluarkan dari dataset.

Sebanyak 40 kondisi dengan jumlah sampel kurang dari 1.000 ditandai untuk pemeriksaan lebih lanjut. Kondisi tersebut tidak otomatis dihapus karena penyebab ketidaklengkapan sampel belum dipastikan.

## 7. Catatan Keterbatasan

1. Data IMU yang tersedia berasal dari satu kanal ESP32 stasioner, bukan IMU ponsel peserta seperti yang direncanakan.
2. Tidak tersedia pemetaan eksplisit antara kanal IMU dan masing-masing partisipan.
3. Frekuensi sampling nominal berdasarkan median timestamp sekitar 500 Hz, berbeda dari target 100 Hz.
4. Timestamp mengandung duplikasi, interval tidak positif, dan celah hingga 4,15 detik.
5. Empat puluh kondisi memiliki jumlah sampel di bawah 1.000.
6. Dua penanda sinkronisasi dan kecocokannya dengan citra kamera belum dapat diverifikasi.
7. SHA-256 `log.txt` berbeda dari nilai pada manifest asli.
8. Data belum dapat dianggap sebagai dataset final untuk klasifikasi gestur berbasis IMU ponsel.

## 8. Tindak Lanjut

1. Mengonfirmasi ketidaksesuaian SHA-256 `log.txt` kepada pengelola meja.
2. Mengonfirmasi ketersediaan data IMU ponsel peserta dan pemetaan sensor terhadap partisipan.
3. Memastikan ketersediaan citra kamera historis dan bukti dua penanda sinkronisasi.
4. Menyelidiki 40 kondisi dengan jumlah sampel rendah serta ketidakteraturan timestamp.
5. Menentukan penanganan data dan kebutuhan resampling setelah sumber serta kualitas data dipastikan.
6. Memastikan seluruh anggota menggunakan berkas yang sama dan memperoleh `data_hash` yang identik.

**Status:** Pemeriksaan jumlah kondisi selesai. Pemeriksaan integritas menemukan satu ketidaksesuaian pada `log.txt`. Pemeriksaan mutu keseluruhan belum dinyatakan lulus karena masih terdapat ketidaksesuaian sumber sensor, masalah kontinuitas timestamp, dan penanda sinkronisasi yang belum terverifikasi.