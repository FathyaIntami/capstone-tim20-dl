# Catatan Model 123450022 (Jalur RNN — Bidirectional GRU)

- **Jalur:** `rnn`
- **Arsitektur:** `nn.GRU` 2 lapis *bidirectional* (`hidden_size=64`) dengan penggabungan *mean pooling* dan *max pooling* pada dimensi waktu, diikuti `LayerNorm`, `Dropout(0.25)`, dan `Linear` menuju `8` kelas gestur dinamis (`JUMLAH_KELAS_TARGET = 8` sesuai `rencana/t20-gestur-imu.yaml`).
- **Masukan:** Mendukung data simulasi sementara maupun sinyal IMU 100 Hz (`200 x 6` setelah membuang 1 detik awal dari `src.protokol.data.muat()`).

## Alasan optimizer
`AdamW` (`lr=1e-3`, `weight_decay=1e-4`) dipilih karena adaptif terhadap skala gradien pada jaringan berulang (*gated recurrent units*) sekaligus memisahkan peluruhan bobot (*decoupled weight decay*) dari pembaruan momen adaptif, sehingga konvergensi pada dataset kecil (`n_train = 118`) lebih stabil dibandingkan SGD polos maupun Adam standar.

## Regularisasi
1. **Dropout** antar lapis GRU (`0.2`) dan pada kepala klasifikasi (`0.25`).
2. **Decoupled Weight Decay** (`1e-4`) melalui `AdamW` dan **`LayerNorm`** sebelum proyeksi linear.
3. **Label Smoothing (`0.1`)** pada `CrossEntropyLoss` (penyempurnaan Sprint 2) untuk menahan *overconfidence* pada data latih kecil.
4. **CosineAnnealingLR (`T_max=40`, `eta_min=1e-5`)** dan **Gradient Clipping (`max_norm=1.0`)**.
5. **Augmentasi Gaussian Jitter (`std=0.03`)** hanya saat fase latih.

## Penyempurnaan Sprint 2 dari temuan Sprint 1
1. Menghilangkan normalisasi ganda yang redundan di `models/123450022/run.py` (karena `src.protokol.data.muat()` sudah menormalisasi berdasarkan data latih) dan mengaktifkan konstanta `JUMLAH_KELAS_TARGET = 8`.
2. Menambahkan `label_smoothing=0.1`, penjadwal `CosineAnnealingLR` (40 epoch), dan augmentasi *Gaussian jitter* saat pelatihan.
3. Membuat skrip reproduksibel [`ablation_sprint2.py`](ablation_sprint2.py) untuk menjalankan 4 eksperimen ablasi + pencarian hyperparameter + evaluasi 3 seed pada data Sprint 1 apa adanya (tanpa rekam ulang).

## Pencarian hyperparameter (tabel)

Semua dijalankan lewat `python models/123450022/ablation_sprint2.py` (`seed=1`, `n_train=118`, `n_val=23`):

| Konfigurasi | `hidden_size` | `lr` | `label_smoothing` | `jitter_std` | `val_acc` | `val_macro_f1` | Durasi (s) |
|---|---|---|---|---|---|---|---|
| Sprint 1 awal (25 epoch, tanpa LS/aug) | 64 | 1e-3 | 0.0 | 0.00 | 0.1739 | 0.0956 | 10.9 |
| `H1` (kapasitas kecil, lr lambat) | 32 | 3e-4 | 0.1 | 0.03 | 0.1304 | 0.0679 | 9.0 |
| `H2` (kapasitas besar, lr sedang) | 128 | 5e-4 | 0.1 | 0.03 | 0.1739 | 0.0812 | 21.2 |
| `M5` (40 epoch, tanpa LS & jitter) | 64 | 1e-3 | 0.0 | 0.00 | 0.0870 | 0.0505 | 11.8 |
| **`M1` (Konfigurasi akhir Sprint 2)** | **64** | **1e-3** | **0.1** | **0.03** | **0.1304** | **0.0667** | **11.9** |

## Ablation Sprint 2 (≥ 2)

Semua eksperimen di bawah dijalankan secara reproduksibel lewat `python models/123450022/ablation_sprint2.py` pada data Sprint 1 apa adanya.

### 1. Bukti modalitas: arsip apa adanya (`I0`) vs IMU ponsel (`I1`) [Utama]

| Varian | Berkas | Kanal | Laju median | Cakupan kondisi lolos protokol |
|---|---|---|---|---|
| `I0` (Arsip sesi 24 Nov — IMU meja) | `data/imu.csv` | `['k']` (ESP32 stasioner, satuan mentah) | 500,0 Hz (424.734 baris unik) | P01: 33/40, P02: 36/40, P03: 19/40, P04: 30/40, P05: 23/40, P06: 30/40 (total 171/240) |
| `I1` (IMU ponsel `phyphox` 8 Des 10:50–11:04) | `data/imu_ponsel_20261208.csv` (`proses_imu_ponsel.py`) | 6 kanal SI (`ax..az` m/s², `gx..gz` rad/s, `Apple iPhone15,4`) | 99,71 Hz → 100,0 Hz (78.386 baris) | 748/783 dtk aktif, **391** jendela `200×6` siap uji; **belum ada `label.csv` pasangan** (`0` berkas `imu-P0x.csv` berlabel) |

**Kesimpulan:** Rekaman `phyphox` 8 Des (`I1`) sudah berhasil disinkronkan ke 100 Hz (`391` jendela `200×6` gerak nyata dengan `std_acc = [2.53, 1.857, 2.384] m/s²`), namun belum memiliki `label.csv` sejajar untuk pelatihan terawasi; sementara arsip `24 Nov` (`I0`) hanya memuat sensor ESP32 stasioner (`imu='k'`).

### 2. Uji geser label: kondisi `k` vs geser `+1/+2/+3` (`G0` vs `G1`) [RNN BiGRU, `seed=1`]

| Varian Geser | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `G0` (+0, label sejajar) | 118 | 23 | 0.2609 | 0.1274 |
| `G1` (+1 kondisi) | 117 | 23 | 0.1739 | 0.1071 |
| `G1` (+2 kondisi) | 116 | 23 | 0.2609 | 0.1066 |
| `G1` (+3 kondisi) | 115 | 23 | 0.1304 | 0.0563 |

**Kesimpulan:** Pergeseran label `+1` hingga `+2` menghasilkan akurasi yang masih sejajar dengan `G0` (0,1739–0,2609 vs 0,2609) dan berkisar di dekat tebakan acak (`1/8 = 0,125`), menandakan tidak ada *offset* label tersembunyi melainkan memang ketiadaan sinyal gestur pada data ESP32.

### 3. Split acak per contoh (`S0`) vs LOPO per partisipan (`S1`) [RNN BiGRU, `seed=1`]

| Varian Split | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `S1` — LOPO (`P01–P04` latih, `P05` val) | 118 | 23 | 0.1304 | 0.0667 |
| `S0` — Acak stratifikasi 80/20 per contoh | 136 | 35 | 0.1143 | 0.0827 |

**Kesimpulan:** Baik split acak per contoh (`S0`) maupun split LOPO yang benar (`S1`) tetap berada di kisaran tebakan acak, menguatkan bahwa rendahnya performa disebabkan oleh modalitas sensor stasioner dan bukan oleh aturan pembagian partisipan.

### 4. Variasi arsitektur & regularisasi RNN pada protokol tim (`seed=1`)

| ID | Varian | `val_acc` | `val_macro_f1` | Parameter (Ukuran fp32) | Latensi CPU (ms/sampel) |
|---|---|---|---|---|---|
| `M1` | **Konfigurasi akhir** (`BiGRU h=64, mean+max, LS=0.1, aug`) | 0.1304 | 0.0667 | 104.712 (409,0 KB) | 4,62 |
| `M2` | `Unidirectional GRU` (`bidirectional=False`) | 0.1739 | 0.0714 | 40.072 (156,5 KB) | 2,30 |
| `M3` | `Bidirectional LSTM` (`nn.LSTM`) | 0.1304 | 0.0563 | 138.760 (542,0 KB) | 4,62 |
| `M4` | `BiGRU Last-Hidden-Only` (`pooling="last"`) | 0.1739 | 0.1417 | 103.432 (404,0 KB) | 4,50 |
| `M5` | `BiGRU` tanpa `label_smoothing` & tanpa `jitter` | 0.0870 | 0.0505 | 104.712 (409,0 KB) | 4,58 |

**Kesimpulan:** Penambahan `label_smoothing=0.1` dan `jitter=0.03` mencegah keruntuhan performa pada `M5` (`val_macro_f1` naik dari `0,0505` ke `0,0667`), sementara variasi `M1–M4` seluruhnya berfluktuasi di sekitar tebakan acak pada data ESP32 (dengan `M2` paling ringkas di `156,5 KB` / `2,30 ms` dan `M4` mencapai `val_macro_f1 = 0,1417` pada seed 1).

## Hasil 3 seed konfigurasi akhir

Dijalankan melalui `python models/123450022/run.py --seed 1`, `--seed 2`, `--seed 3` (tanpa `--final` karena Sprint 2 belum mengevaluasi data uji):

| Konfigurasi | seed | `val_acc` | `val_macro_f1` | durasi (s) | `data_hash` |
|---|---|---|---|---|---|
| `M1` BiGRU Sprint 2 | 1 | 0.130435 | 0.066667 | 12.01 | `b3866322255e51c44021e9ef74d84b2f` |
| `M1` BiGRU Sprint 2 | 2 | 0.130435 | 0.123918 | 11.99 | `b3866322255e51c44021e9ef74d84b2f` |
| `M1` BiGRU Sprint 2 | 3 | 0.217391 | 0.120139 | 14.0* | `b3866322255e51c44021e9ef74d84b2f` |
| **Rerata ± Simpangan Baku** | **1–3** | **0.1594 ± 0.0410** | **0.1036 ± 0.0261** | **12.03** | `b3866322255e51c44021e9ef74d84b2f` |

*\*Catatan: durasi pada `results/123450022/metrics.json` terbaru (`seed=3`) adalah `14.0` s saat dijalankan via `run.py` (termasuk overhead pemuatan CSV), sedangkan rata-rata waktu latih di `ablation_sprint2.py` adalah `12.03` s.*

- **Batas berlaku:** Perbandingan tetap sah untuk verifikasi pipeline tim (`data_hash = b3866322255e51c44021e9ef74d84b2f`), namun belum mencerminkan akurasi pengenalan gestur ponsel yang sesungguhnya karena sumber `data/imu.csv` berasal dari ESP32 stasioner (Status Tim L3).
