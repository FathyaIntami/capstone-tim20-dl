# Catatan model 123450060 — Jalur CNN (1D-ResConvNet)

## Alasan optimizer

Dipilih **Adam** dengan `lr=3e-4` dan `weight_decay=1e-4`.

- Adam lebih cepat konvergen dibandingkan SGD biasa pada dataset kecil (`n_train=118`)
  karena estimasi momen adaptif mengurangi sensitivitas terhadap skala gradien.
- Eksperimen awal Sprint 1 dengan `lr=1e-3` menunjukkan konvergensi kurang stabil;
  `lr=3e-4` dipadukan dengan `CosineAnnealingLR` memberikan penurunan loss yang lebih halus.
- Alternatif AdamW tidak dipilih karena regularisasi L2 melalui `weight_decay=1e-4` pada Adam
  sudah memadai pada skala parameter model ini (~969.928 parameter).

## Regularisasi

1. **Dropout (`p=0.4`)** di dalam `ResConvBlock` dan pada head linear.
2. **L2 / `weight_decay=1e-4`** melalui optimizer Adam.
3. **BatchNorm1d** setelah setiap `Conv1d` pada blok residual.
4. **Label Smoothing (`0.1`)** pada `CrossEntropyLoss` (penyempurnaan Sprint 2) untuk mencegah
   prediksi terlalu percaya diri pada data latih kecil dan berderau.
5. **Early stopping (`patience=25`)** berdasarkan `val_loss` terendah (penyempurnaan Sprint 2,
   menggantikan pemilihan *checkpoint* berbasis `val_f1` yang diskret dan mudah berfluktuasi pada `n_val=23`).
6. **CosineAnnealingLR (`T_max=150, eta_min=1e-6`)** dan **Gradient clipping (`max_norm=1.0`)**.
7. **Augmentasi data** (hanya saat latih): Gaussian jitter (`std=0.05`) + random time-shift (`±10` sampel).

## Penyempurnaan Sprint 2 dari temuan Sprint 1

1. Mengubah `ConvBlock` polos menjadi **`ResConvBlock`** (dua lapisan `Conv1d` + *skip connection* `1×1`) agar aliran gradien lebih stabil.
2. Menambahkan **`label_smoothing=0.1`** dan mengganti kriteria *checkpoint* terbaik ke **`val_loss` terendah**.
3. Menambahkan skrip diagnostik & ablation [`ablation_sprint2.py`](ablation_sprint2.py) untuk menguji batas modalitas data secara kuantitatif sesuai arahan pembimbing.

## Pencarian hyperparameter (tabel)

| Konfigurasi | channels | kernel_size | lr | dropout | label_smoothing | val_acc (seed 1) | val_macro_f1 (seed 1) |
|---|---|---|---|---|---|---|---|
| Sprint 1 (CNN polos, ckpt `val_f1`) | [64, 128, 256] | 7 | 3e-4 | 0.4 | 0.0 | 0.1739 | 0.0683 |
| Sprint 2 kapasitas kecil (`M4`) | [32, 64, 128] | 5 | 3e-4 | 0.4 | 0.1 | 0.0435 | 0.0104 |
| Sprint 2 tanpa Dropout & LS (`M3`) | [64, 128, 256] | 7 | 3e-4 | 0.0 | 0.0 | 0.2174 | 0.0446 |
| **Sprint 2 Akhir (`M1`, ResCNN)** | **[64, 128, 256]** | **7** | **3e-4** | **0.4** | **0.1** | **0.0870** | **0.0227** |

## Ablation Sprint 2 (≥ 2)

Semua eksperimen di bawah dijalankan secara reproduksibel lewat `python models/123450060/ablation_sprint2.py` pada data Sprint 1 apa adanya (tanpa pengambilan data ulang).

### 1. Bukti modalitas: arsip apa adanya (`I0`) vs berkas IMU ponsel (`I1`) [Utama]

| Varian | Berkas | Kanal | Laju median | Cakupan kondisi lolos protokol |
|---|---|---|---|---|
| `I0` (Arsip Sprint 1 — IMU meja) | `data/imu.csv` | `['k']` (ESP32 stasioner) | 500,0 Hz (424.734 baris unik) | P01: 33/40, P02: 36/40, P03: 19/40, P04: 30/40, P05: 23/40, P06: 30/40 (total 171/240) |
| `I0` (Arsip Sprint 1 — Kamera fallback) | `data/kamera/*.jpg` | RGB 640×480 | 1,01 fps (1.168 bingkai) | P01: 140, P02: 139, P03: 139, P04: 140, P05: 140, P06: 138 bingkai |
| `I1` (IMU ponsel peserta) | `imu-P0x.csv` | — | — | **0 berkas ditemukan** (tidak tersedia di arsip sesi) |

**Kesimpulan:** Karena `imu-P0x.csv` (`I1`) tidak ditemukan di arsip sesi dan `data/imu.csv` (`I0`) hanya merekam sensor ESP32 stasioner di meja (`imu='k'`), dataset saat ini tidak memuat sinyal gerak ponsel sehingga pertanyaan kasus belum dapat dijawab dari data yang ada.

### 2. Uji geser label: kondisi `k` vs geser `+1/+2/+3` (`G0` vs `G1`) [Utama, Non-DL LogReg seed=2026]

| Modalitas | Geser | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|---|
| IMU ESP32 (`imu.csv`) | `G0` (+0) | 118 | 23 | 0.0870 | 0.0556 |
| IMU ESP32 (`imu.csv`) | `G1` (+1) | 117 | 23 | 0.0870 | 0.0670 |
| IMU ESP32 (`imu.csv`) | `G1` (+2) | 116 | 23 | 0.0435 | 0.0312 |
| IMU ESP32 (`imu.csv`) | `G1` (+3) | 115 | 23 | 0.0435 | 0.0312 |
| Kamera fallback (1 fps) | `G0` (+0) | 160 | 40 | 0.1250 | 0.0278 |
| Kamera fallback (1 fps) | `G1` (+1) | 159 | 40 | 0.1250 | 0.0278 |
| Kamera fallback (1 fps) | `G1` (+2) | 158 | 40 | 0.1250 | 0.0278 |
| Kamera fallback (1 fps) | `G1` (+3) | 157 | 40 | 0.1000 | 0.0227 |

**Kesimpulan:** Akurasi model linear sederhana tetap datar di sekitar tebakan acak (1/8 = 0,125) pada seluruh geseran `+0` hingga `+3`, membuktikan tidak ada pergeseran label yang tersembunyi melainkan memang ketiadaan sinyal gestur pada modalitas yang tersedia.

### 3. Split acak per contoh (`S0`) vs per partisipan / LOPO (`S1`) [seed=1]

| Varian Split | Model | `val_acc` | `val_macro_f1` |
|---|---|---|---|
| `S1` — LOPO (`P01–P04` latih, `P05` val) | CNN (`IMUConvNet`) | 0.0870 | 0.0227 |
| `S0` — Acak 80/20 per contoh | CNN (`IMUConvNet`) | 0.1143 | 0.0256 |
| `S1` — LOPO (`P01–P04` latih, `P05` val) | Non-DL (`LogisticRegression`) | 0.0870 | 0.0556 |
| `S0` — Acak 80/20 per contoh | Non-DL (`LogisticRegression`) | 0.1429 | 0.1480 |

**Kesimpulan:** Split acak per contoh (`S0`) menaikkan skor `LogisticRegression` (dari 0,0556 menjadi 0,1480) akibat kebocoran artefak antar-partisipan yang sama antara latih dan validasi, sedangkan evaluasi LOPO yang benar (`S1`) menunjukkan performa jatuh setara/di bawah tebakan acak.

### 4. Variasi komponen CNN pada protokol tim (`seed=1`)

| ID | Varian | `val_acc` | `val_macro_f1` | Latensi CPU (ms/sampel) | Ukuran bobot fp32 (KB) |
|---|---|---|---|---|---|
| `M1` | **Konfigurasi akhir** (`ResCNN + LS 0.1 + Drop 0.4 + Aug`) | 0.0870 | 0.0227 | 0.576 | 3788.8 |
| `M2` | Tanpa Augmentasi (`jitter=0, shift=0`) | 0.0870 | 0.0217 | 0.577 | 3788.8 |
| `M3` | Tanpa Dropout & Label Smoothing | 0.2174 | 0.0446 | 0.555 | 3788.8 |
| `M4` | Kapasitas kecil (`[32,64,128], k=5`) | 0.0435 | 0.0104 | 0.492 | 739.2 |

**Kesimpulan:** Tanpa Dropout & Label Smoothing (`M3`) akurasi tampak naik (0,2174) hanya karena model kolaps memprediksi kelas tertentu pada noise ESP32, sementara semua varian tetap berada di kisaran tebakan acak (1/8 = 0,125).

## Hasil konfigurasi akhir & diagnostik (Sprint 2)

Sesuai panduan tugas #21 (*"Tiga seed hanya setelah jalur ini di atas tebakan acak pada protokol yang benar. Bila tetap setara acak, cukup satu seed dan tuliskan diagnostiknya"*), karena performa jalur CNN pada protokol LOPO masih setara/di bawah tebakan acak (1/8 = 0,125) akibat ketiadaan data IMU ponsel (`I1`), maka dijalankan **1 seed (`seed=1`)** tanpa `--final`:

| Konfigurasi | seed | val_acc | val_macro_f1 | durasi (s) | data_hash |
|---|---|---|---|---|---|
| CNN Sprint 2 (`M1` ResCNN) | 1 | 0.0870 | 0.0227 | 17.3 | `b3866322255e51c44021e9ef74d84b2f` |

- Pembanding non-DL tim (`baseline_rf`, seed 2026): `val_acc=0.1739`, `val_macro_f1=0.1124`.
- Pembanding `baseline` (logistik, seed 1): `val_acc=0.1304`, `val_macro_f1=0.0288`.
- **Batas berlaku & alasan:** Skor setara acak ini sah sebagai diagnostik karena berkas `imu.csv` berasal dari ESP32 stasioner di meja (`imu='k'`), bukan IMU ponsel peserta.
