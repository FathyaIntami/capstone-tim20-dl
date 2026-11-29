# Protokol evaluasi tim — Tim 20

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request* baru yang disetujui pembimbing.

| Butir | Isi |
|----|----|
| Kasus (dari kartu Kasus tim) | Gestur dinamis dari IMU ponsel (kamera sebagai acuan) |
| Sumber dataset | <https://github.com/sains-data/capstone-dl-2026-starter> (tautan dataset sesuai kartu Kasus tim) |
| Jenis tugas (`TUGAS`) | klasifikasi |
| Target / label | Delapan kelas gestur: lambaian, putar searah jarum jam, putar berlawanan arah jarum jam, tarik ke bawah, dorong ke depan, ketuk udara dua kali, geser ke kiri, dan geser ke kanan |
| Ukuran data latih / validasi / uji | Belum ditetapkan; menunggu data IMU ponsel (phyphox) selesai disinkronkan dan dipotong menjadi jendela |
| Cara split | LOPO (*Leave-One-Participant-Out*): data uji dipisahkan berdasarkan partisipan. Pemisahan data latih dan validasi juga mempertahankan kelompok partisipan agar tidak terjadi kebocoran data. Seed 2026 digunakan untuk pengacakan jika diperlukan |
| Metrik utama untuk komparasi | macro-F1 |
| Praproses yang sama untuk semua model | Menggunakan enam kanal IMU ponsel (ax, ay, az, gx, gy, gz). Data disinkronkan dengan timestamp laptop dan label gestur. Satu detik pertama setiap kondisi dibuang, kemudian data dipotong menjadi jendela 200 sampel pada 100 Hz. Normalisasi dihitung hanya dari data latih dan diterapkan secara konsisten pada data validasi serta uji |
| Anggaran komputasi per run | ≤ 20 menit pelatihan per run di CPU laptop |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | Belum tersedia; diisi dari `results/baseline/metrics.json` setelah data IMU ponsel tersedia dan baseline dijalankan |

Disetujui pembimbing pada: Belum disetujui (tautan *pull request* belum tersedia).

## Catatan status data

Data `imu.csv` dari sesi meja berasal dari sensor ESP32 stasioner, bukan IMU ponsel peserta. Oleh karena itu, data tersebut belum sesuai sebagai masukan utama untuk klasifikasi gestur dinamis. Hasil eksperimen CNN dan Random Forest pada data tersebut hanya digunakan sebagai pengujian sementara pipeline, bukan sebagai hasil evaluasi performa model pada data gestur yang valid.

Data IMU ponsel dari phyphox masih menunggu proses sinkronisasi dengan timestamp laptop sebelum digunakan dalam eksperimen dan evaluasi utama.
