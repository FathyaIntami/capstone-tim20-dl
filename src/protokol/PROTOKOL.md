# Protokol evaluasi tim — Tim 20: Gestur Dinamis IMU Ponsel

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Gestur dinamis dari IMU ponsel (kamera sebagai acuan) |
| Sumber dataset | Rekaman meja Tim 20 — `data/sesi-20261124-102721/` (slot operator 24 Nov 2026) |
| Jenis tugas (`TUGAS`) | klasifikasi |
| Target / label | 8 gestur dinamis: lambaian, putar searah jarum jam, putar berlawanan arah, tarik ke bawah, dorong ke depan, ketuk udara dua kali, geser ke kiri, geser ke kanan |
| Masukan model | IMU 6-kanal (ax,ay,az,gx,gy,gz) ~100 Hz, jendela 200 sampel (2 detik setelah buang 1 detik pertama) |
| Ukuran data latih / validasi / uji | ≈160 / 40 / 40 (4 partisipan latih, 1 val, 1 uji) |
| Cara split | Per partisipan (leave-one-participant-out): P03–P06 → latih, P01 → validasi, P02 → uji. Konstan, tidak bergantung seed. |
| Metrik utama untuk komparasi | macro-F1 (val_macro_f1) |
| Praproses yang sama untuk semua model | Buang 1 detik pertama per kondisi; normalisasi mean/std per-kanal dari data latih saja; panjang jendela tetap 200 sampel |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | (dihitung otomatis dari `results/baseline/metrics.json`) |

Disetujui pembimbing pada: … (tautan *pull request*)
