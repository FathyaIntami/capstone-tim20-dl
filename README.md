# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.

---

## Reproduksi Tim 20 (Neuron)

- **Kasus**: Gestur dinamis dari IMU ponsel (`rencana/t20-gestur-imu.yaml`, 8 kelas gestur, 6 partisipan `P01–P06`, 240 kondisi).
- **Pembagian jalur model**:
  - `123450060` (Ridho): `cnn` — CNN dari nol
  - `123450095` (Fathya): `tl` — Transfer Learning (spektrogram IMU ke MobileNetV2)
  - `123450022` (Vany): `rnn` — Bidirectional GRU
  - `123450023` (Dharu): `trf` — Transformer Encoder
  - `123450057` (Sarah): `ae` — Autoencoder

### Persiapan Data & Perintah Reproduksi
1. Tempatkan berkas sesi (`data/imu.csv`, `data/label.csv`, `data/sesi-manifest.json` dari arsip `tim20_sesi-20261124-102721.tar.gz`) di folder `data/` sesuai `data/MANIFEST.json` (`data_hash: b3866322255e51c44021e9ef74d84b2f`).
2. Jalankan perintah berikut dari akar repositori:

```bash
pip install -r requirements.txt scikit-learn

# 1. Jalankan baseline starter dan pembanding non-DL (Random Forest + FFT)
python -m src.common.baseline --seed 1
python -m src.common.baseline_rf --seed 1

# 2. Jalankan salah satu jalur anggota (contoh RNN, NIM 123450022)
python models/123450022/run.py --seed 1

# 3. Jalankan seluruh baseline + 5 model tim dan rakit reports/hasil_komparasi.md
python run_all.py --seeds 1          # verifikasi Sprint 1 (1 seed)
python run_all.py --seeds 1 2 3      # evaluasi akhir (3 seed)

# 4. Jalankan inferensi & diagnostik Purwarupa B-min (#28)
python purwarupa/inferensi.py

# 5. (Opsional) Pra-pemrosesan arsip phyphox ponsel ke grid 100 Hz 6-kanal (I1)
python models/123450022/proses_imu_ponsel.py path_ke_arsip_phyphox.zip
```

---

## Purwarupa B-min (Sprint 2 — `#28`)

- **Jalur terpilih**: **Autoencoder (`ae`, NIM `123450057`, seed 1)** sebagai artefak B-min terbaik sementara pada data sesi 24 Nov 2026 (`val_acc = 0.2609`, `val_macro_f1 = 0.2068`), diekspor ke `purwarupa/model_bmin.joblib`.
- **Alasan pemilihan (akurasi + ukuran + latensi)**:
  - Pada data L3 saat ini, jalur `ae` mencatat `val_acc` (`0.2609`) dan `val_macro_f1` (`0.2068`) tertinggi di antara seluruh jalur tim (`baseline_rf`: `0.1739 / 0.1086`; `rnn`: `0.1594 ± 0.0410 / 0.1036 ± 0.0261` 3 seed; `tl`: `0.1304 / 0.1815`; `cnn`: `0.0870 / 0.0227`; `trf`: `0.1304 / 0.0620`).
  - Ukuran berkas terkompresi sangat ringan (**`141,44 KB`** vs bobot `rnn` BiGRU `409,0 KB` dan `ResCNN` `3.788,8 KB` fp32) serta latensi inferensi CPU **0,0062 ms/sampel** (vs `rnn` `4,62 ms/sampel` dan `ResCNN` `0,58 ms/sampel`).
  - **Catatan kandidat ketika IMU ponsel tersedia**: setelah berkas `imu-P0x.csv` ponsel masuk dan skor melampaui tebakan acak, kandidat utama purwarupa urutan waktu adalah **`rnn` (`UniGRU` 156,5 KB / 2,30 ms atau `BiGRU` 409,0 KB / 4,62 ms)** atau **`cnn` 1-D**.
- **Pembatasan Status L3**: Berkas `imu-P0x.csv` ponsel berjumlah `0`; sinyal `data/imu.csv` berasal dari ESP32 stasioner (`imu='k'`). Model B-min ini **belum layak** mengendalikan aktuator Meja 5 Volt secara nyata dan disajikan sebagai bukti jalur inferensi ujung-ke-ujung tanpa klaim akurasi gestur ponsel.

### Contoh Inferensi pada Data Validasi (`P05`, bukan data uji `P06`)
Dihasilkan melalui `python purwarupa/inferensi.py`:

| Indeks Validasi | Label Asli | Prediksi Model | Cocok |
|---|---|---|---|
| `P05[00]` | `geser ke kanan` | `geser ke kiri` | Tidak |
| `P05[04]` | `putar searah jarum jam` | `geser ke kiri` | Tidak |
| `P05[08]` | `geser ke kiri` | `putar searah jarum jam` | Tidak |
| `P05[13]` | `geser ke kiri` | `geser ke kiri` | Ya |
| `P05[18]` | `putar berlawanan arah` | `putar berlawanan arah` | Ya |


