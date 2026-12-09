# Klasifikasi Gestur Dinamis Berbasis Sinyal IMU Ponsel: Komparasi Lima Keluarga Model Deep Learning

Repositori resmi **Tim 20 (Neuron)** — Program Studi Sains Data, Institut Teknologi Sumatera (ITERA), mata kuliah **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model** (*Data Science Workbench*).

---

## Ikhtisar Kasus & Pertanyaan Penelitian

Proyek ini membangun dan membandingkan lima keluarga arsitektur *Deep Learning* beserta dua pembanding non-*Deep Learning* untuk mengklasifikasikan **8 kelas gestur dinamis pergelangan tangan** menggunakan sinyal sensor *Inertial Measurement Unit* (IMU: akselerometer dan giroskop 3-sumbu pada frekuensi cuplik 100 Hz) yang direkam melalui ponsel.

**Pertanyaan Penelitian:**
1. Seberapa baik lima keluarga model *Deep Learning* (`CNN`, `Transfer Learning`, `RNN/BiGRU`, `Transformer Encoder`, dan `Autoencoder`) menggeneralisasi pengenalan 8 kelas gestur dinamis terhadap partisipan baru yang belum pernah dilihat saat pelatihan (*Leave-One-Participant-Out* / LOPO)?
2. Bagaimana perbandingan performa akurasi, *macro-F1*, ukuran berkas model, dan latensi inferensi antar-keluarga model ketika dievaluasi secara seragam dalam tiga *random seed* (`seed 1, 2, 3`) serta dibandingkan terhadap pembanding non-DL (*Majority/Logistic Baseline* dan *Random Forest + Fitur FFT*)?

---

## Data Meja & Protokol Evaluasi (LOPO)

- **Sesi & Dataset Utama:** Sesi `sesi-20261124-102721` + `web-20261124-102727-00d6` yang diproses menjadi `data/imu_ponsel_windows.npz` (`240 × 200 × 6` @ `100 Hz`, jendela waktu 2,0 detik, 6 kanal: `ax, ay, az, gx, gy, gz`, `data_hash`: `4e048a8a4aa8021941d26c610d60de80`).
- **Kelas Gestur (8 kelas):** `dorong ke depan`, `tarik ke bawah`, `putar searah jarum jam`, `putar berlawanan arah`, `geser ke kiri`, `geser ke kanan`, `ketuk udara sekali`, `ketuk udara dua kali`.
- **Protokol Pembagian Data (*Leave-One-Participant-Out* — LOPO):**
  - **Data Latih (`train`):** Partisipan `P01 – P04` (`160` sampel)
  - **Data Validasi (`val`):** Partisipan `P05` (`40` sampel) — digunakan untuk pemilihan arsitektur, penyetelan *hyperparameter*, dan studi ablasi.
  - **Data Uji (`test`):** Partisipan `P06` (`40` sampel) — dikunci hingga evaluasi akhir.
- **Metrik Evaluasi:** Akurasi (*Accuracy*) dan *Macro-F1* yang dilaporkan sebagai **rerata ± simpangan baku dari 3 seed** (`seed 1, 2, 3`).

---

## Anggota Tim & Pembagian Jalur Model

| NIM | Nama Anggota | Peran Tim | Jalur Model | Arsitektur |
|---|---|---|---|---|
| `123450060` | **Ridho Benedictus Togi Manik** | Koordinator | `cnn` | 1D CNN dari nol (Modul 05) |
| `123450095` | **Fathya Intami Gusda** | Integrator | `tl` | Transfer Learning / Fine-tuning (Spektrogram STFT $\rightarrow$ MobileNetV2) |
| `123450022` | **Vany Salsabila Putri** | Reproduksi & Demo | `rnn` | Bidirectional GRU (`BiGRU`) |
| `123450023` | **Dharu Cahyoaji Sasongko** | Penjaga Data & Evaluasi | `trf` | Transformer Encoder |
| `123450057` | **Sarah Wasti** | Analisis Utama | `ae` | 1D Convolutional Autoencoder + Klasifikasi Representasi Laten |

Dokumen lengkap tim tersedia pada [`reports/tim.md`](reports/tim.md), laporan perorangan pada `reports/individu/<nim>.md`, serta log pemanfaatan AI pada [`AI_LOG.md`](AI_LOG.md).

---

## Tabel Komparasi Hasil (3 Seed: `1, 2, 3`)

Hasil evaluasi seragam seluruh model pada protokol LOPO (`reports/hasil_komparasi.md`, dibangkitkan otomatis melalui `python run_all.py --seeds 1 2 3`):

| Jalur / Model | Pemilik | Kategori | Val Accuracy (3 Seed) | Val Macro-F1 (3 Seed) |
|---|---|---|---|---|
| `baseline` | Starter | Non-DL (Baseline) | `0.1250 ± 0.0000` | `0.0278 ± 0.0000` |
| `baseline_rf` | Tim 20 | Non-DL (Random Forest + FFT) | `0.1750 ± 0.0000` | `0.1710 ± 0.0000` |
| `rnn` (`BiGRU`) | `123450022` (Vany) | Deep Learning | **`0.1667 ± 0.0773`** *(maks `0.2750`)* | **`0.1459 ± 0.0739`** *(maks `0.2495`)* |
| `trf` (`Transformer`) | `123450023` (Dharu) | Deep Learning | `0.1000 ± 0.0354` *(maks `0.1500`)* | `0.0893 ± 0.0422` *(maks `0.1484`)* |
| `ae` (`Autoencoder`) | `123450057` (Sarah) | Deep Learning | `0.1000 ± 0.0000` | `0.0542 ± 0.0000` |
| `cnn` (`1D CNN`) | `123450060` (Ridho) | Deep Learning | `0.1250 ± 0.0000` | `0.0278 ± 0.0000` |
| `tl` (`MobileNetV2 STFT`) | `123450095` (Fathya) | Deep Learning | `0.1250 ± 0.0000` | `0.0278 ± 0.0000` |

---

## Purwarupa B-min (Sprint 2 — `#28`)

- **Jalur Terpilih:** **RNN (`rnn`, BiGRU `hidden_size=32, lr=3e-4`, NIM `123450022`, seed 1)** diekspor ke `purwarupa/model_bmin.joblib`.
- **Pertimbangan Akurasi, Ukuran, & Latensi:**
  - Mencapai skor validasi tertinggi di antara seluruh model *Deep Learning* tim pada `data/imu_ponsel_windows.npz` (`val_acc = 0.2750`, `val_macro_f1 = 0.2495` pada seed 1).
  - Ukuran berkas terkompresi sangat ringan (**`103,04 KB`**) dengan latensi inferensi CPU **4,05 ms/sampel** (median `4,03 ms`), memenuhi anggaran inferensi lokal secara real-time.

### Contoh Keluaran Inferensi Validasi (`P05`, bukan data uji `P06`)
Dihasilkan melalui `python purwarupa/inferensi.py`:

| Indeks Validasi | Label Asli | Prediksi Model | Cocok |
|---|---|---|---|
| `P05[00]` | `putar berlawanan arah` | `putar berlawanan arah` | Ya |
| `P05[08]` | `tarik ke bawah` | `dorong ke depan` | Tidak |
| `P05[16]` | `putar searah jarum jam` | `tarik ke bawah` | Tidak |
| `P05[24]` | `putar berlawanan arah` | `ketuk udara dua kali` | Tidak |
| `P05[34]` | `dorong ke depan` | `tarik ke bawah` | Tidak |

---

## Batas Berlaku Data & Keterbatasan

- Sesuai catatan Penjaga Data (`models/123450023/catatan.md`), dataset `data/imu_ponsel_windows.npz` berasal dari rekaman sensor `phyphox` pada 8 Desember 2026 yang dipangkas secara simetris ke durasi 720 detik tanpa penanda sinkronisasi perangkat keras independen.
- Varians antar-*seed* dan generalisasi lintas-partisipan masih terbatas akibat jumlah partisipan latih yang kecil (`4` partisipan) dan pergeseran distribusi orientasi genggaman ponsel antar-individu. Model purwarupa B-min belum layak digunakan untuk mengendalikan aktuator perangkat keras nyata sebelum sinkronisasi waktu terverifikasi.

---

## Struktur Repositori

- **`src/common/`** — modul evaluasi baku: `evaluate`, `split` (LOPO), `manifest` (`data_hash`), `baseline`, `baseline_rf`
- **`src/protokol/`** — modul protokol tim: `data.py`, `mutu.py` (verifikasi integritas & `data_hash`), `analisis.py`, `PROTOKOL.md`
- **`data/`** — dataset kasus tim (tidak di-commit; diverifikasi lewat `data/MANIFEST.json`)
- **`models/<nim>/`** — kode arsitektur model, pelatihan, dan `run.py` milik masing-masing anggota tim
- **`results/<nim>/`** — artefak hasil evaluasi anggota: `pred_val.npy`, `pred_test.npy`, `metrics.json`
- **`purwarupa/`** — model terkompresi B-min (`model_bmin.joblib`) dan skrip `inferensi.py`
- **`reports/`** — laporan tim (`tim.md`), tabel komparasi (`hasil_komparasi.md`), dan laporan individu
- **`AI_LOG.md`** — catatan transparansi penggunaan AI tim
- **`run_all.py`** — skrip reproduksi satu perintah untuk seluruh baseline & 5 jalur model

---

## Cara menjalankan ulang

    cd <repo-tim-20>
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

    # Data: sesi + web (+ imu-P0x.csv per partisipan setelah diarsipkan)
    # sesi-20261124-102721 + web-20261124-102727-00d6
    # cocokkan MANIFEST.json (tambah sha256 IMU bila baru)

    python -m src.protokol.mutu          # WAJIB: IMU ada/hilang, uji geser, cakupan
    python -m pytest -q

    # Hanya setelah IMU + label terverifikasi:
    python run_all.py --seeds 1 2 3
    python -m src.protokol.analisis

- **Inferensi & Diagnostik Purwarupa B-min:** `python purwarupa/inferensi.py`
- **Catatan Uji Klon Bersih:** Terukur **608,5 detik** untuk `python run_all.py --seeds 1 2 3` pada CPU Laptop Windows 11, Python 3.11 (`data_hash`: `4e048a8a4aa8021941d26c610d60de80`).

---

Lisensi: MIT — Program Studi Sains Data ITERA (2026).
