# CATATAN SESI DATA — TIM 20

## 1. Identitas Sesi

- **Tanggal sesi:** 24 November 2026
- **Berkas sumber:** `tim20_sesi-20261124-102721.tar.gz`
- **Data yang diperiksa:** `imu.csv`, `label.csv`, dan `manifest.json`
- **Jumlah partisipan:** 6
- **Jumlah kondisi:** 240 kondisi

## 2. Pemeriksaan Jumlah Kondisi

Rencana pengumpulan data:
- 8 gestur
- 5 ulangan untuk setiap gestur
- 40 kondisi untuk setiap partisipan
- 6 partisipan
- Total target: 240 kondisi

Berdasarkan pemeriksaan awal, tercatat 240 kondisi atau sesuai dengan target pengumpulan data.

## 3. Pemeriksaan Data IMU

- Jumlah baris: 426.280
- Jumlah kolom: 9
- Berkas IMU yang tersedia: `imu.csv`
- Sumber sensor: ESP32 stasioner, bukan IMU ponsel peserta.
- Estimasi frekuensi sampling nominal berdasarkan timestamp: sekitar 500 Hz.
- Terdapat timestamp berulang dan ketidakteraturan interval yang perlu diperiksa lebih lanjut.

## 4. Pemeriksaan Penanda dan Sinkronisasi

Pemeriksaan dua lonjakan penanda pada awal berkas IMU dan kecocokannya dengan citra kamera belum dapat dinyatakan selesai. Bukti citra kamera dan hasil verifikasi sinkronisasi belum tersedia dalam pemeriksaan ini.

## 5. Kondisi yang Dikeluarkan

Pada pemeriksaan awal, belum ditetapkan kondisi yang dikeluarkan. Pemeriksaan lanjutan terhadap penanda, timestamp, dan kelengkapan rekaman diperlukan sebelum data dinyatakan lolos pemeriksaan mutu.

## 6. Catatan Keterbatasan

Data IMU pada sesi ini berasal dari sensor ESP32 stasioner, bukan IMU ponsel peserta. Oleh karena itu, data belum dapat dianggap sebagai data utama untuk klasifikasi gestur berbasis IMU ponsel.

Frekuensi sampling nominal juga belum sesuai dengan target 100 Hz. Resampling dan validasi lanjutan diperlukan sebelum data digunakan dalam eksperimen yang mensyaratkan frekuensi tersebut.

## 7. Tindak Lanjut

1. Memastikan ketersediaan data IMU ponsel peserta.
2. Memverifikasi dua lonjakan penanda menggunakan data IMU dan citra kamera.
3. Memeriksa timestamp dan melakukan resampling apabila diperlukan.
4. Memperbarui catatan apabila ditemukan kondisi yang harus dikeluarkan.
5. Memastikan seluruh anggota menggunakan `data_hash` yang sama.

**Status:** Pemeriksaan awal selesai, pemeriksaan mutu lanjutan masih diperlukan.