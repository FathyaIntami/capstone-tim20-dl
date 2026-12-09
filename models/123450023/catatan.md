
# Catatan Model 123450023 — Transformer

## 1. Alasan Optimizer

Optimizer yang digunakan adalah AdamW dengan learning rate 0,001 dan weight decay 0,0001. AdamW dipilih karena menggabungkan adaptasi learning rate berdasarkan estimasi momen gradien dengan regularisasi weight decay yang diterapkan secara terpisah dari pembaruan gradien. Konfigurasi ini digunakan untuk melatih Transformer Encoder pada data IMU enam kanal.

## 2. Regularisasi

Regularisasi utama menggunakan dropout sebesar 0,1 pada konfigurasi baseline. Dropout digunakan untuk mengurangi ketergantungan model terhadap neuron tertentu selama pelatihan dan membantu mengendalikan overfitting.

Pengaruh dropout diperiksa melalui ablation dengan membandingkan dropout 0,1 dan dropout 0,0. Hasil pengujian menunjukkan bahwa kedua konfigurasi memperoleh accuracy yang sama, tetapi baseline memiliki macro-F1 sedikit lebih tinggi.

## 3. Pencarian Hyperparameter

Eksperimen dilakukan dengan mempertahankan arsitektur Transformer Encoder dan menguji variasi dropout serta pooling.

| Parameter | Konfigurasi |
|---|---|
| Model | Transformer Encoder |
| Input | 200 × 6 |
| d_model | 32 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Feedforward dimension | 64 |
| Activation | GELU |
| Optimizer | AdamW |
| Learning rate | 0,001 |
| Weight decay | 0,0001 |
| Batch size | 32 |
| Epoch | 30 |
| Loss function | Cross Entropy |
| Seed eksperimen ablation | 1 |

## 4. Ablation

Ablation dilakukan menggunakan seed 1 dengan pembagian data dan konfigurasi pelatihan yang sama. Setiap eksperimen mengubah satu komponen dari baseline.

| Varian | Dropout | Pooling | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| Baseline | 0,1 | Mean | 0,150000 | 0,148397 |
| Dropout 0 | 0,0 | Mean | 0,150000 | 0,148019 |
| Max pooling | 0,1 | Max | 0,025000 | 0,022727 |

### Analisis Ablation

**Ablation 1 — Dropout**

Penghilangan dropout menghasilkan accuracy yang sama dengan baseline, yaitu 0,15. Namun, macro-F1 baseline sedikit lebih tinggi dibandingkan konfigurasi dropout 0. Dengan demikian, dropout 0,1 dipertahankan sebagai konfigurasi baseline.

**Ablation 2 — Pooling**

Penggunaan max pooling menghasilkan accuracy 0,025 dan macro-F1 0,022727. Hasil tersebut lebih rendah dibandingkan mean pooling. Pada eksperimen ini, mean pooling memberikan hasil validasi yang lebih baik sehingga dipertahankan.

Berdasarkan kedua eksperimen, konfigurasi baseline dengan dropout 0,1 dan mean pooling dipilih sebagai konfigurasi sementara.

## 5. Hasil 3 Seed Konfigurasi Akhir

Konfigurasi yang dipilih sementara adalah baseline dengan dropout 0,1 dan mean pooling.

Hasil eksperimen baseline yang telah tersedia:

| Seed | Accuracy | Macro-F1 |
|---|---:|---:|
| 1 | 0,150000 | 0,148397 |
| 2 | 0,075000 | 0,051190 |
| 3 | 0,075000 | 0,068362 |

Rata-rata:
- Accuracy: 0,100000
- Macro-F1: 0,089316

Hasil menunjukkan bahwa performa model masih rendah dan belum konsisten melampaui baseline tebakan acak untuk delapan kelas, yaitu accuracy 0,125. Oleh karena itu, model belum dapat dinyatakan memiliki kemampuan generalisasi yang memadai.

Evaluasi menggunakan validation set dengan pembagian partisipan:
- Train: P01–P04
- Validation: P05
- Test: P06

Normalisasi dilakukan menggunakan statistik data training saja. Test set tidak digunakan dalam eksperimen Sprint 2.

### Keterbatasan Eksperimen

Data IMU ponsel dibentuk menjadi 240 jendela gestur berukuran 200 × 6. Pemotongan waktu menggunakan rentang rekaman yang dipangkas secara seimbang pada awal dan akhir agar diperoleh durasi 720 detik.

Namun, sinkronisasi absolut antara awal rekaman IMU dan urutan label belum terverifikasi menggunakan penanda waktu independen. Oleh karena itu, hasil eksperimen perlu ditafsirkan dengan mempertimbangkan keterbatasan tersebut.

Selain itu, performa validasi yang rendah menunjukkan bahwa model masih memerlukan pemeriksaan lebih lanjut terhadap kesesuaian data, label, dan generalisasi antarpartisipan.

## Keterbatasan dan provenance data

Data IMU ponsel yang digunakan dalam eksperimen ini direkam pada 8 Desember 2026. Dengan demikian, data tersebut bukan bagian dari arsip data Sprint 1 tanggal 24 November 2026 dan penggunaannya merupakan keterbatasan terhadap ketentuan Sprint 2 yang mensyaratkan penggunaan data Sprint 1 apa adanya. Urutan 240 gestur mengikuti urutan label yang tersedia, tetapi sinkronisasi waktu antara rekaman sensor dan label belum diverifikasi secara independen. Pemotongan durasi rekaman dilakukan berdasarkan asumsi pemangkasan simetris, sehingga hasil eksperimen perlu ditafsirkan dengan mempertimbangkan ketidakpastian alignment tersebut.

Nilai `data_hash` pada `metrics.json` belum dapat dinyatakan sebagai hash yang memverifikasi berkas IMU ponsel. Kesesuaiannya dengan `MANIFEST.json` tim juga belum terverifikasi.