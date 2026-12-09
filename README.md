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

- **Jalur terpilih**: **RNN (`rnn`, BiGRU `hidden_size=32, lr=3e-4`, NIM `123450022`, seed 1)** sebagai model *deep learning* dengan skor validasi tertinggi di tim pada `data/imu_ponsel_windows.npz` (`val_acc = 0.2750`, `val_macro_f1 = 0.2495`), diekspor ke `purwarupa/model_bmin.joblib`.
- **Alasan pemilihan (akurasi + ukuran + latensi)**:
  - Pada `data/imu_ponsel_windows.npz` (`240 × 200 × 6 @ 100 Hz`, `P01–P04` latih / `P05` val `n=40`), jalur `rnn` (`seed 1`) mencapai `val_acc = 0.2750` / `val_macro_f1 = 0.2495` (rerata 3 seed `0.1667 ± 0.0773 / 0.1459 ± 0.0739`), mengungguli `baseline_rf` (`0.1750 / 0.1710`), `trf` (`123450023`, `0.1500 / 0.1484` seed 1, rerata 3 seed `0.1000 / 0.0893`), dan `ae` (`123450057`, `0.1000 / 0.0542`).
  - Ukuran berkas `purwarupa/model_bmin.joblib` terkompresi sangat ringan (**`103,04 KB`**) dan latensi inferensi CPU **4,05 ms/sampel** (median `4,03 ms`), memenuhi batas komputasi untuk inferensi lokal.
- **Pembatasan Provenance & Sinkronisasi**: Sesuai catatan Penjaga Data (`models/123450023/catatan.md`), `data/imu_ponsel_windows.npz` berasal dari rekaman `phyphox` 8 Desember 2026 yang dipangkas secara simetris ke 720 s tanpa penanda sinkronisasi independen, dan varians antar-seed masih tinggi. Model B-min ini belum layak mengendalikan aktuator Meja 5 Volt nyata sebelum sinkronisasi waktu terverifikasi.

### Contoh Inferensi pada Data Validasi (`P05`, bukan data uji `P06`)
Dihasilkan melalui `python purwarupa/inferensi.py`:

| Indeks Validasi | Label Asli | Prediksi Model | Cocok |
|---|---|---|---|
| `P05[00]` | `putar berlawanan arah` | `putar berlawanan arah` | Ya |
| `P05[08]` | `tarik ke bawah` | `dorong ke depan` | Tidak |
| `P05[16]` | `putar searah jarum jam` | `tarik ke bawah` | Tidak |
| `P05[24]` | `putar berlawanan arah` | `ketuk udara dua kali` | Tidak |
| `P05[34]` | `dorong ke depan` | `tarik ke bawah` | Tidak |


