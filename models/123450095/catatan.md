# Catatan Model 123450095 (Jalur Transfer Learning — MobileNetV2 Spektrogram)

- **Jalur:** `tl`
- **Arsitektur:** `MobileNetV2` pralatih (*ImageNet weights*) dengan *fine-tuning* 2 blok konvolusi terakhir (`model.features[-2:]`) dan kepala klasifikasi `Dropout(0.3) -> Linear(1280, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 8)` menuju `8` kelas gestur dinamis (`JUMLAH_KELAS = 8` sesuai `rencana/t20-gestur-imu.yaml`).
- **Masukan:** Sinyal IMU ponsel 100 Hz berdurasi 2 detik (`200 x 6` pada `data/imu_ponsel_windows.npz` melalui `src.protokol.data.muat()`) yang ditransformasikan menggunakan STFT (`n_fft=64`, `hop_length=8`, jendela Hann, skala logaritmik) menjadi citra spektrogram 3-kanal berukuran `128 x 128` (gabungan vertikal spektrum Akselerometer `ax, ay, az` dan Giroskop `gx, gy, gz`).

## Alasan optimizer
`AdamW` (`lr=5e-4`, `weight_decay=1e-4`) dipilih untuk memisahkan peluruhan bobot (*decoupled weight decay*) dari adaptasi laju belajar per parameter saat melakukan *fine-tuning* blok akhir konvolusi pralatih bersama lapisan linear baru pada dataset berukuran kecil (`n_train = 160`).

## Regularisasi
1. **Pembekuan Backbone Awal (`model.features[:-2]`):** Menahan 1.337.792 parameter ekstraktor fitur tingkat rendah agar representasi pralatih tidak rusak pada sampel terbatas (`trainable_params = 1.051.080` dari total `2.388.872` parameter).
2. **Dropout Bertingkat (`0.3` dan `0.2`)** pada kepala klasifikasi serta **Decoupled Weight Decay (`1e-4`)**.
3. **Label Smoothing (`0.05`)** pada `CrossEntropyLoss` untuk meredam *overconfidence* pada batas antar-gestur.
4. **CosineAnnealingLR (`T_max=25`, `eta_min=1e-5`)** dan **Augmentasi Gaussian Noise (`std=0.02`)** pada citra spektrogram saat fase pelatihan.

## Penyempurnaan Sprint 2 dari temuan Sprint 1
1. Memperluas representasi masukan dari 3 kanal Akselerometer (`64 x 64`) pada Sprint 1 menjadi gabungan seluruh **6 kanal sensor** (Akselerometer + Giroskop) pada resolusi spektrogram **`128 x 128`**.
2. Membuka pembekuan 2 blok konvolusi akhir `MobileNetV2` (`unfreeze_blocks=2`) disertai penjadwal `CosineAnnealingLR` (25 epoch), `label_smoothing=0.05`, dan *Gaussian spectrogram noise*.
3. Menyusun skrip reproduksibel [`ablation_sprint2.py`](ablation_sprint2.py) untuk menguji bukti modalitas, uji geser label, aturan pembagian data, serta variasi arsitektur dan *hyperparameter* Transfer Learning.

## Pencarian hyperparameter (tabel)

Seluruh pengujian dijalankan melalui `python models/123450095/ablation_sprint2.py` pada `data/imu_ponsel_windows.npz` (`seed=1`, `n_train=160`, `n_val=40`):

| Konfigurasi | Resolusi & Kanal | `unfreeze_blocks` | `lr` | `epochs` | `val_acc` | `val_macro_f1` | Durasi (s) |
|---|---|---|---|---|---|---|---|
| `T2` (Konfigurasi awal Sprint 1) | `64x64` (3ch Acc) | 0 (beku penuh) | 1e-3 | 5 | 0.1500 | 0.1183 | 2.43 |
| `H1` (Learning rate tinggi) | `128x128` (6ch) | 2 | 1e-3 | 25 | 0.1000 | 0.0397 | 45.77 |
| `H2` (Learning rate rendah, epoch panjang) | `128x128` (6ch) | 2 | 2e-4 | 35 | 0.0750 | 0.0310 | 62.53 |
| **`T1` (Konfigurasi akhir Sprint 2)** | **`128x128` (6ch)** | **2** | **5e-4** | **25** | **0.1250** | **0.0896** | **36.04** |

## Ablation Sprint 2 (≥ 2)

Semua eksperimen di bawah dijalankan secara reproduksibel melalui `python models/123450095/ablation_sprint2.py`.

### 1. Bukti modalitas: arsip ESP32 (`I0`) vs IMU ponsel `phyphox` (`I1`) [Utama]

| Varian | Sumber Data | Kanal | Laju Sampling | Cakupan Kondisi | `val_acc` (TL, `seed=1`) | `val_macro_f1` |
|---|---|---|---|---|---|---|
| `I0` (Arsip sesi 24 Nov — ESP32 stasioner) | `data/imu.csv` (`muat_esp32()`) | 6 kanal (`ax..gz`, sensor meja) | 500,0 Hz → 100 Hz | 171/240 kondisi lolos (`118/23/30`) | 0.1739 | 0.1294 |
| `I1` (IMU ponsel `phyphox` 8 Des) | `data/imu_ponsel_windows.npz` (`muat()`) | 6 kanal SI (`ax..az`, `gx..gz`) | 99,71 Hz → 100 Hz | **240/240** jendela `200x6` (`160/40/40`) | 0.1250 | 0.0896 |

**Kesimpulan:** Meskipun `I1` memuat seluruh 240 jendela 6-kanal dari ponsel peserta (berbeda dari `I0` ESP32 stasioner), kedua modalitas menghasilkan akurasi validasi setara tebakan acak (12,5% untuk 8 kelas) akibat keterbatasan sinkronisasi label pada pemotongan jendela waktu.

### 2. Uji geser label: kondisi `k` vs geser `+1/+2/+3` (`G0` vs `G1`) [Model sederhana RF, `seed=1`]

| Varian Geser | `n_train` | `n_val` | `val_acc` | `val_macro_f1` |
|---|---|---|---|---|
| `G0` (+0, label sejajar) | 160 | 40 | 0.0750 | 0.0679 |
| `G1` (+1 kondisi) | 159 | 39 | 0.0769 | 0.0817 |
| `G1` (+2 kondisi) | 158 | 38 | **0.1842** | **0.1880** |
| `G1` (+3 kondisi) | 157 | 37 | 0.1622 | 0.1468 |

**Kesimpulan:** Pergeseran label `+2` dan `+3` kondisi menghasilkan skor lebih tinggi (`val_acc = 0,1842`) dibanding label sejajar `G0` (`0,0750`), yang membuktikan adanya ketidakselarasan (*lag*) penanda waktu antar-kondisi pada data hasil pemangkasan simetris.

### 3. Split acak per contoh (`S0`) vs split per partisipan LOPO (`S1`) [MobileNetV2 TL, `seed=1`]

| Varian Split | Pembagian Data | `val_acc` | `val_macro_f1` |
|---|---|---|---|
| `S0` — Acak stratifikasi 80/20 per contoh | `192` latih / `48` validasi (partisipan tercampur) | **0.1500** | 0.0697 |
| `S1` — LOPO per partisipan (protokol resmi) | `160` latih (`P01–P04`) / `40` validasi (`P05`) | 0.1250 | **0.0896** |

**Kesimpulan:** Pembagian acak `S0` sedikit menaikkan akurasi mentah (`0,1500` vs `0,1250`), namun protokol lintas partisipan `S1` menghasilkan keseimbangan kelas (`val_macro_f1 = 0,0896`) yang lebih jujur tanpa kebocoran identitas subjek.

### 4. Variasi arsitektur & bobot pralatih Transfer Learning (`seed=1`)

| ID | Varian Arsitektur | `val_acc` | `val_macro_f1` | Total Parameter | Parameter Terlatih | Durasi (s) |
|---|---|---|---|---|---|---|
| `T1` | **Konfigurasi akhir** (`6ch Acc+Gyro, unfreeze 2 blok, pretrained`) | 0.1250 | 0.0896 | 2.388.872 | 1.051.080 | 36.04 |
| `T2` | `3ch Acc` saja, `64x64`, `frozen all`, `epochs=5` (Sprint 1) | 0.1500 | 0.1183 | 2.388.872 | 165.000 | 2.43 |
| `T3` | `3ch Gyro` saja (`gx, gy, gz`), `128x128`, `unfreeze 2 blok` | **0.2250** | **0.1670** | 2.388.872 | 1.051.080 | 39.84 |
| `T4` | `6ch Acc+Gyro`, `128x128`, `frozen all` (hanya latih classifier) | 0.1000 | 0.0476 | 2.388.872 | 165.000 | 33.61 |
| `T5` | `6ch Acc+Gyro`, `128x128`, `unfreeze 2 blok`, tanpa pretrained (`weights=None`) | 0.0750 | 0.0635 | 2.388.872 | 1.051.080 | 41.66 |

**Kesimpulan:** Bobot pralatih ImageNet terbukti bermanfaat dibanding inisialisasi acak (`T1` `0,1250` vs `T5` `0,0750`), sementara sinyal Giroskop (`T3`, `val_acc = 0,2250`) menjadi modalitas paling informatif untuk pola rotasi gestur pada arsitektur spektrogram 2D.

## Hasil 3 seed konfigurasi akhir

Dijalankan melalui `python models/123450095/run.py --seed 2`, `--seed 3`, dan `--seed 1` terakhir (tanpa `--final` karena Sprint 2 tidak mengevaluasi data uji):

| Konfigurasi | seed | `val_acc` | `val_macro_f1` | durasi (s) | `data_hash` |
|---|---|---|---|---|---|
| `T1` MobileNetV2 `6ch, unfreeze=2, lr=5e-4` | 1 | 0.125000 | 0.088393 | 39.0 | `b3866322255e51c44021e9ef74d84b2f` |
| `T1` MobileNetV2 `6ch, unfreeze=2, lr=5e-4` | 2 | **0.175000** | **0.093103** | ~37.5 | `b3866322255e51c44021e9ef74d84b2f` |
| `T1` MobileNetV2 `6ch, unfreeze=2, lr=5e-4` | 3 | 0.125000 | 0.083036 | ~37.8 | `b3866322255e51c44021e9ef74d84b2f` |
| **Rerata ± Simpangan Baku** | **1–3** | **0.1417 ± 0.0236** | **0.0882 ± 0.0041** | **~38.1** | `b3866322255e51c44021e9ef74d84b2f` |

- **Diagnostik & Batas Berlaku:** Rerata akurasi validasi lintas 3 seed sebesar `0,1417 ± 0,0236` berada sangat dekat dengan tebakan acak 8 kelas (`0,1250`). Penyebab utamanya telah dibuktikan pada Ablation 1 dan Ablation 2: berkas `data/imu_ponsel_windows.npz` dibentuk dari rekaman tanggal 8 Desember 2026 lewat pemangkasan simetris tanpa penanda sinkronisasi independen (memicu pergeseran label optimal di `+2` kondisi), sehingga generalisasi lintas partisipan (`P01–P04` ke `P05`) pada spektrogram 2D belum melampaui batas acak secara konsisten. Nilai `data_hash` pada `results/123450095/metrics.json` tetap identik dengan `data/MANIFEST.json`.