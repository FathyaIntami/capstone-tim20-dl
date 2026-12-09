# Protokol Evaluasi Tim 20

Dokumen ini mencatat protokol evaluasi dan perubahan sumber data dari Sprint 1 ke Sprint 2. Perubahan protokol mengikuti keputusan tim dan perlu memperoleh persetujuan pembimbing melalui *pull request*.

## 1. Identitas dan tujuan penelitian

| Butir | Isi |
|---|---|
| Kasus | Klasifikasi gestur dinamis menggunakan IMU ponsel |
| Jenis tugas (`TUGAS`) | Klasifikasi |
| Target / label | Delapan kelas gestur |
| Kanal masukan | Enam kanal: ax, ay, az, gx, gy, gz |
| Frekuensi sampling target | 100 Hz |
| Panjang jendela | 200 sampel (2 detik) |
| Metrik utama | Macro-F1 |
| Metrik tambahan | Akurasi |
| Anggaran komputasi | Maksimal 20 menit pelatihan per run pada CPU laptop |

Delapan kelas gestur yang digunakan adalah:
1. Dorong ke depan
2. Geser ke kanan
3. Geser ke kiri
4. Ketuk udara dua kali
5. Lambaian
6. Putar berlawanan arah
7. Putar searah jarum jam
8. Tarik ke bawah

## 2. Sumber dan perubahan dataset

### Sprint 1 — Data diagnostik ESP32

Data sesi 24 November 2026 terdiri atas `data/imu.csv`, `data/label.csv`, dan `data/sesi-manifest.json`. Sensor yang digunakan adalah ESP32 stasioner, bukan IMU ponsel yang dikenakan peserta.

Data tersebut memiliki 426.280 baris IMU dan 240 kondisi pada enam partisipan. Frekuensi sampling nominal berdasarkan timestamp sekitar 500 Hz. Data digunakan untuk pemeriksaan mutu sumber data dan verifikasi pipeline, bukan sebagai representasi final pengenalan gestur menggunakan IMU ponsel.

### Sprint 2 — Data utama IMU ponsel

Sumber masukan eksperimen Sprint 2 adalah `data/imu_ponsel_windows.npz`, yang dibentuk dari rekaman akselerometer dan giroskop ponsel.

Struktur dataset:
- 240 window.
- Enam partisipan (P01–P06).
- Delapan kelas gestur.
- Enam kanal IMU.
- Setiap window berukuran 200 × 6 pada frekuensi target 100 Hz.

Data ESP32 Sprint 1 tetap dipertahankan sebagai arsip diagnostik dan tidak digunakan sebagai sumber utama model Sprint 2.

## 3. Praproses data

Rekaman akselerometer dan giroskop ponsel diproses dengan langkah berikut:
1. Membaca kanal akselerometer dan giroskop.
2. Membersihkan nilai yang tidak valid dan mengurutkan timestamp.
3. Menggabungkan timestamp duplikat dengan perataan nilai.
4. Menentukan rentang waktu bersama kedua sensor.
5. Melakukan interpolasi ke grid sampling 100 Hz.
6. Membentuk 240 window berukuran 200 sampel berdasarkan urutan kondisi pada `data/label.csv`.
7. Menyimpan window, label gestur, dan identitas partisipan ke `data/imu_ponsel_windows.npz`.

Pembentukan window menggunakan asumsi setiap kondisi berlangsung selama tiga detik, dengan satu detik awal dibuang dan dua detik berikutnya digunakan sebagai window. Penyelarasan label mengikuti urutan baris pada `data/label.csv`.

**Batasan:** kesesuaian urutan rekaman ponsel dengan seluruh kondisi label serta sinkronisasi terhadap video belum diverifikasi secara independen menggunakan penanda waktu atau bukti video. Karena itu, kesesuaian label terhadap gerakan aktual belum dapat dinyatakan tervalidasi sepenuhnya.

## 4. Pembagian data

Pembagian dilakukan berdasarkan identitas partisipan untuk menghindari kebocoran antarpartisipan.

| Split | Partisipan | Jumlah window |
|---|---|---:|
| Latih | P01, P02, P03, P04 | 160 |
| Validasi | P05 | 40 |
| Uji | P06 | 40 |
| Total | P01–P06 | 240 |

Pembagian ini merupakan pemisahan partisipan tetap, bukan pengacakan window. Seed 2026 tetap dicatat sebagai seed protokol umum, tetapi tidak digunakan untuk mengacak pembagian partisipan tersebut.

## 5. Normalisasi dan pencegahan kebocoran

Statistik mean dan standar deviasi dihitung hanya dari data latih. Statistik yang sama diterapkan pada data validasi dan data uji. Jika standar deviasi suatu kanal bernilai nol, nilainya diganti menjadi satu untuk menghindari pembagian dengan nol.

Setiap partisipan hanya berada pada satu kelompok split. Tidak boleh ada window dari partisipan yang sama pada kelompok latih dan validasi maupun kelompok lainnya.

## 6. Evaluasi model

Eksperimen Sprint 2 dirancang menggunakan sumber data IMU ponsel, pembagian berdasarkan partisipan, dan prosedur normalisasi yang ditetapkan dalam protokol ini. Konsistensi penerapan protokol pada setiap hasil eksperimen perlu diperiksa melalui konfigurasi dan metadata masing-masing eksperimen. Hasil eksperimen dari Sprint 1 atau eksperimen yang menggunakan manifest berbeda tidak dianggap menggunakan identitas dataset yang sama.

Metrik utama untuk komparasi adalah macro-F1, sedangkan akurasi digunakan sebagai metrik tambahan. Hasil konfigurasi akhir dilaporkan berdasarkan tiga seed apabila eksperimen tiga seed tersedia.

Data uji P06 tidak digunakan untuk pemilihan model, penyetelan hiperparameter, atau perbandingan selama pengembangan. Evaluasi data uji hanya dilakukan satu kali oleh Penjaga Data pada sprint terakhir melalui mekanisme `--final`.

## 7. Sidik dataset (`data_hash`)

`data_hash` dihitung oleh `src/common/manifest.py` berdasarkan isi berkas yang tercantum dalam `data/MANIFEST.json` dan parameter split. Nilai hash tidak boleh diisi atau diubah secara manual.

Manifest Sprint 1 menggunakan berkas data ESP32. Manifest tersebut belum dapat digunakan untuk mengklaim identitas dataset utama Sprint 2. Pembaruan manifest untuk dataset ponsel harus disepakati dan diverifikasi bersama seluruh anggota tim sebelum hash Sprint 2 dibekukan.

Hasil eksperimen yang dibuat dengan manifest lama tetap mempertahankan hash saat eksperimen tersebut dijalankan. Hash lama tidak boleh diganti secara retrospektif.

## 8. Catatan mutu dan keterbatasan data

Pemeriksaan data Sprint 1 menemukan beberapa keterbatasan:
- Sensor yang digunakan adalah ESP32 stasioner, bukan IMU ponsel peserta.
- Terdapat timestamp duplikat dan interval waktu tidak teratur.
- Terdapat kondisi dengan jumlah sampel lebih sedikit dari kondisi lainnya.
- Pemetaan kanal sensor terhadap partisipan tidak tersedia secara eksplisit.
- Bukti sinkronisasi penanda gerakan dengan video belum terverifikasi.
- Hash berkas `log.txt` tidak sesuai dengan nilai pada manifest sesi.

Keterbatasan tersebut menjadi alasan data ESP32 tidak digunakan sebagai sumber utama eksperimen klasifikasi gestur ponsel Sprint 2.

Dataset ponsel Sprint 2 telah tersedia dalam bentuk window dan digunakan oleh loader utama `src.protokol.data.muat()`. Namun, validitas penyelarasan label terhadap gerakan aktual masih menjadi keterbatasan yang perlu dicatat.

## 9. Status persetujuan

Disetujui pembimbing: Belum dikonfirmasi.

Tautan pull request persetujuan: Belum tersedia.