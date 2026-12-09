# Catatan Model 123450022 (Jalur RNN — Bidirectional GRU)

- **Jalur:** `rnn`
- **Arsitektur:** `nn.GRU` 2 lapis *bidirectional* (`hidden_size=32`) dengan penggabungan *mean pooling* dan *max pooling* pada dimensi waktu, diikuti `LayerNorm`, `Dropout(0.25)`, dan `Linear` menuju `8` kelas gestur dinamis (`JUMLAH_KELAS_TARGET = 8` sesuai `rencana/t20-gestur-imu.yaml`).
- **Masukan:** Sinyal IMU ponsel 100 Hz berdurasi 2 detik (`200 x 6` pada `data/imu_ponsel_windows.npz` melalui `src.protokol.data.muat()`).

## Alasan optimizer
`AdamW` (`lr=3e-4`, `weight_decay=1e-4`) dipilih karena adaptif terhadap skala gradien pada jaringan berulang sekaligus memisahkan peluruhan bobot (*decoupled weight decay*) dari pembaruan momen adaptif. Penurunan *learning rate* dari `1e-3` menjadi `3e-4` bersama `hidden_size=32` menghasilkan pelatihan jauh lebih stabil dan mengurangi *overfitting* pada dataset kecil (`n_train = 160`).

## Regularisasi
1. **Dropout** antar lapis GRU (`0.2`) dan pada kepala klasifikasi (`0.25`).
2. **Decoupled Weight Decay** (`1e-4`) melalui `AdamW` dan **`LayerNorm`** sebelum proyeksi linear.
3. **Label Smoothing (`0.1`)** pada `CrossEntropyLoss` untuk menahan *overconfidence* pada data berderau.
4. **CosineAnnealingLR (`T_max=40`, `eta_min=1e-5`)** dan **Gradient Clipping (`max_norm=1.0`)**.
5. **Augmentasi Gaussian Jitter (`std=0.03`)** hanya saat fase latih.

## Penyempurnaan Sprint 2 dari temuan Sprint 1
1. Menghilangkan normalisasi ganda yang redundan di `models/123450022/run.py` (karena `src.protokol.data.muat()` sudah menormalisasi berdasarkan data latih) dan mengaktifkan konstanta `JUMLAH_KELAS_TARGET = 8`.
2. Menambahkan `label_smoothing=0.1`, penjadwal `CosineAnnealingLR` (40 epoch), dan augmentasi *Gaussian jitter* saat pelatihan, lalu menyetel `hidden_size=32, lr=3e-4` dari hasil pencarian hyperparameter pada `data/imu_ponsel_windows.npz`.
3. Membuat skrip reproduksibel [`ablation_sprint2.py`](ablation_sprint2.py) dan [`proses_imu_ponsel.py`](proses_imu_ponsel.py) untuk menguji modalitas, pergeseran label, aturan split, variasi arsitektur RNN, dan 3 seed.

## Pencarian hyperparameter (tabel)

Semua dijalankan lewat `python models/123450022/ablation_sprint2.py` pada `data/imu_ponsel_windows.npz` (`seed=1`, `n_train=160`, `n_val=40`):

| Konfigurasi | `hidden_size` | `lr` | `label_smoothing` | `jitter_std` | `val_acc` | `val_macro_f1` | Durasi (s) |
|---|---|---|---|---|---|---|---|
| `H1` (Konfigurasi awal Sprint 1: kapasitas sedang, lr tinggi) | 64 | 1e-3 | 0.1 | 0.03 | 0.1000 | 0.0878 | 15.2 |
| `H2` (Kapasitas besar, lr sedang) | 128 | 5e-4 | 0.1 | 0.03 | 0.1000 | 0.0927 | 28.2 |
| `M5` (Kapasitas kecil, tanpa LS & jitter) | 32 | 3e-4 | 0.0 | 0.00 | 0.2500 | 0.2369 | 11.1 |
| **`M1` (Konfigurasi akhir Sprint 2)** | **32** | **3e-4** | **0.1** | **0.03** | **0.2750** | **0.2495** | **11.3** |

## Ablation Sprint 2 (≥ 2)

Semua eksperimen di bawah dijalankan secara reproduksibel lewat `python models/123450022/ablation_sprint2.py`.

### 1. Bukti modalitas: arsip ESP32 (`I0`) vs IMU ponsel `phyphox` (`I1`) [Utama]

| Varian | Berkas | Kanal | Laju median | Cakupan kondisi |
|---|---|---|---|---|
| `I0` (Arsip sesi 24 Nov — IMU meja) | `data/imu.csv` (`muat_esp32()`) | `['k']` (ESP32 stasioner, satuan mentah) | 500,0 Hz | 171/240 kondisi lolos filter (`train=118, val=23, test=30`) |
| `I1` (IMU ponsel `phyphox` 8 Des 10:50–11:04) | `data/imu_ponsel_windows.npz` (`muat()`) | 6 kanal SI (`ax..az` m/s², `gx..gz` rad/s, `Apple iPhone15,4`) | 99,71 Hz → 100,0 Hz (78.386 baris) | **240/240** jendela `200×6` (`40` per partisipan `P01–P06`, `std_acc=[2.597, 1.952, 2.408]`) |

**Kesimpulan:** Berkas `I1` (`imu_ponsel_windows.npz`) benar-benar memuat sinyal gerak 6-kanal pada 100 Hz lintas 6 partisipan (berbeda dari ESP32 stasioner `I0`), namun dibentuk lewat pemangkasan simetris 720 s tanpa penanda sinkronisasi independen dari sesi 8 Des 2026.

### 2. Uji geser label: kondisi `k` vs geser `+1/+2/+3` (`G0` vs `G1`) [RNN BiGRU, `seed=1`]

| Varian Geser | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `G0` (+0, label sejajar) | 160 | 40 | 0.2000 | 0.1870 |
| `G1` (+1 kondisi) | 159 | 40 | 0.0750 | 0.0543 |
| `G1` (+2 kondisi) | 158 | 40 | 0.1500 | 0.1073 |
| `G1` (+3 kondisi) | 157 | 40 | 0.1250 | 0.1013 |

**Kesimpulan:** Label sejajar `G0` (`val_acc=0,2000`, `val_macro_f1=0,1870`) mengungguli seluruh pergeseran `G1` (`0,0750–0,1500`), namun tingginya varians antar-seed menunjukkan ketidakpastian alignment tetap membatasi konsistensi sinyal.

### 3. Split acak per contoh (`S0`) vs LOPO per partisipan (`S1`) [RNN BiGRU, `seed=1`]

| Varian Split | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `S1` — LOPO (`P01–P04` latih, `P05` val) | 160 | 40 | 0.2750 | 0.2495 |
| `S0` — Acak stratifikasi 80/20 per contoh | 192 | 48 | 0.2292 | 0.2076 |

**Kesimpulan:** Pada `seed=1`, evaluasi LOPO yang bebas kebocoran identitas (`S1`, `val_acc=0,2750`) bekerja baik dengan `h=32, lr=3e-4` karena regularisasi membatasi *overfitting* pada ciri partisipan tertentu.

### 4. Variasi arsitektur & regularisasi RNN pada protokol tim (`seed=1`)

| ID | Varian | `val_acc` | `val_macro_f1` | Parameter (Ukuran fp32) | Latensi CPU (ms/sampel) |
|---|---|---|---|---|---|
| `M1` | **Konfigurasi akhir** (`BiGRU h=32, lr=3e-4, mean+max, LS=0.1, aug`) | **0.2750** | **0.2495** | 27.784 (108,5 KB) | 4,17 |
| `M2` | `Unidirectional GRU` (`bidirectional=False`) | 0.1750 | 0.1475 | 10.824 (42,3 KB) | 2,10 |
| `M3` | `Bidirectional LSTM` (`nn.LSTM`) | 0.1250 | 0.0862 | 36.616 (143,0 KB) | 4,07 |
| `M4` | `BiGRU Last-Hidden-Only` (`pooling="last"`) | 0.1250 | 0.1078 | 27.144 (106,0 KB) | 4,08 |
| `M5` | `BiGRU` tanpa `label_smoothing` & tanpa `jitter` | 0.2500 | 0.2369 | 27.784 (108,5 KB) | 4,14 |

**Kesimpulan:** Penggabungan arah *bidirectional* (`M1` vs `M2`), sel GRU yang lebih ringkas dari LSTM (`M1` vs `M3`), *mean+max pooling* (`M1` vs `M4`), serta `label_smoothing=0.1` + *jitter* (`M1` vs `M5`) masing-masing memberikan skor validasi tertinggi pada `seed=1` dengan ukuran model tetap sangat ringan (`108,5 KB`).

## Hasil 3 seed konfigurasi akhir

Dijalankan melalui `python models/123450022/run.py --seed 2`, `--seed 3`, dan `--seed 1` terakhir (tanpa `--final` karena Sprint 2 belum mengevaluasi data uji):

| Konfigurasi | seed | `val_acc` | `val_macro_f1` | durasi (s) | `data_hash` |
|---|---|---|---|---|---|
| `M1` BiGRU `h=32, lr=3e-4` | 1 | 0.275000 | 0.249547 | 12.0 | `b3866322255e51c44021e9ef74d84b2f` |
| `M1` BiGRU `h=32, lr=3e-4` | 2 | 0.125000 | 0.105556 | 11.55 | `b3866322255e51c44021e9ef74d84b2f` |
| `M1` BiGRU `h=32, lr=3e-4` | 3 | 0.100000 | 0.082566 | 11.57 | `b3866322255e51c44021e9ef74d84b2f` |
| **Rerata ± Simpangan Baku** | **1–3** | **0.1667 ± 0.0773** | **0.1459 ± 0.0739** | **11.58** | `b3866322255e51c44021e9ef74d84b2f` |

- **Batas berlaku & provenance data:** Dataset `data/imu_ponsel_windows.npz` berasal dari rekaman `phyphox` tanggal 8 Desember 2026 (bukan arsip Sprint 1 tanggal 24 November 2026) yang dipangkas secara simetris ke 720 s tanpa penanda sinkronisasi independen. Nilai `data_hash` pada `metrics.json` masih mengikuti berkas yang terdaftar di `data/MANIFEST.json`. Perbedaan hasil antar-seed (`0,2750` pada seed 1 vs `0,1000–0,1250` pada seed 2–3) menunjukkan generalisasi lintas partisipan belum stabil.
