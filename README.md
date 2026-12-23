# Palmora AI — Intelligent Palm Leaf Health Detection

Aplikasi web berbasis **Classical Machine Learning** untuk mendeteksi kondisi kesehatan dan indikasi defisiensi hara daun kelapa sawit menggunakan **Support Vector Machine (SVM)** dengan kombinasi fitur **Histogram of Oriented Gradients (HOG)** dan **Fitur Warna (HSV/RGB)**, dibangun di atas **Scikit-learn** dan **Streamlit**.

Seluruh pipeline tidak menggunakan Deep Learning (tanpa CNN, TensorFlow, PyTorch, maupun YOLO).

---

## Ringkasan Metodologi

| Tahap | Implementasi |
| :--- | :--- |
| **Dataset** | Roboflow *Palm Oil Leaf Disease Using CV* (v1) — 7.088 foto asal unik |
| **Konversi Data** | Bounding box di-crop dengan padding 5% menghasilkan **7.863 sampel daun tunggal** (*zero data leakage* antar split) |
| **Preprocessing** | Koreksi EXIF, auto-orientasi ke *portrait* (rotasi 90° jika `lebar > tinggi`), resize `64×128` (`INTER_AREA`/`INTER_CUBIC`), blur Gaussian `3×3` untuk HOG |
| **Ekstraksi Fitur** | **3.910 fitur (`hog_color`)**: HOG (`3.780`) + Histogram HSV/RGB (`112`) + Color Moments RGB/HSV (`18`) |
| **Model Utama** | `Pipeline(StandardScaler + SVC(kernel='rbf', C=5.0, gamma='scale', class_weight='balanced'))` |
| **Validasi & Tuning** | `GridSearchCV` + `StratifiedGroupKFold` (`3 fold`, dikelompokkan berdasarkan `source_image`, metrik `f1_macro`) |
| **Kalibrasi Probabilitas** | *Platt Scaling* (`FrozenEstimator` + `sigmoid`) pada split `valid` |
| **Antarmuka Web** | Streamlit multi-halaman dengan visualisasi gradien HOG, histogram Hue, dan evaluasi model aktual |

---

## Dataset & Hasil EDA

| Kelas | Train | Valid | Test | Total | Persentase |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Boron** | 714 | 145 | 92 | 951 | 12,09% |
| **Healthy** | 1.540 | 299 | 181 | 2.020 | 25,69% |
| **Kalium** | 1.143 | 222 | 134 | 1.499 | 19,06% |
| **Mg** | 1.230 | 246 | 137 | 1.613 | 20,51% |
| **Nitrogen** | 1.357 | 257 | 166 | 1.780 | 22,64% |
| **Total** | **5.984** | **1.169** | **710** | **7.863** | **100,00%** |

Temuan EDA utama:
- **Ketidakseimbangan kelas (`train`):** `Healthy : Boron = 2,16 : 1` (ditangani dengan `class_weight="balanced"` dan evaluasi `F1-Score`).
- **Orientasi daun ekstrem:** `77,7%` *portrait*, `22,2%` *landscape*, `0,0%` hampir persegi (median rasio `W/H = 0,34`) → melandasi penerapan auto-orientasi `90°` dan resize `64×128`.
- **Multi-crop per foto asal:** kelas `Nitrogen` memiliki rata-rata `1,59 crop/foto` → melandasi penggunaan `StratifiedGroupKFold` berbasis `source_image` saat CV.
- **Pembeda warna:** rata-rata *Hue* `Healthy` adalah `58,5` (hijau segar), sedangkan empat kelas defisiensi turun ke `40,1–43,8` (menguning/klorosis).

---

## Hasil Evaluasi Model

### 1. Performa Utama pada Data `TEST` (710 Sampel Murni)

| Metrik (Raw SVM Pipeline) | Nilai |
| :--- | ---: |
| **Accuracy** | **81,83%** (`0.8183`) |
| **Precision (Macro / Weighted)** | `0.8019` / `0.8212` |
| **Recall (Macro / Weighted)** | `0.7940` / `0.8183` |
| **F1-Score (Macro / Weighted)** | **`0.7967`** / `0.8187` |
| **Support Vectors** | `5.395 / 5.984` (`90,2%`) |

| Kelas | Precision | Recall | F1-Score | Support | ROC-AUC (OvR) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Boron** | 0.7250 | 0.6304 | 0.6744 | 92 | 0.9124 |
| **Healthy** | 0.9441 | 0.9337 | 0.9389 | 181 | 0.9764 |
| **Kalium** | 0.7348 | 0.7239 | 0.7293 | 134 | 0.9053 |
| **Mg** | 0.6731 | 0.7664 | 0.7167 | 137 | 0.8894 |
| **Nitrogen** | 0.9325 | 0.9157 | 0.9240 | 166 | 0.9628 |

- **Kualitas probabilitas terkalibrasi (Platt Scaling pada `TEST`):** Accuracy `0.8183`, F1-Macro `0.7966`, Multi-class Log Loss `0.7713` (tebakan acak 5 kelas ≈ `1.609`), Brier Score `0.3218`, Macro ROC-AUC (OvR) **`0.9293`**, kesepakatan prediksi Raw vs Calibrated **`99,86%`** (`709/710` sampel).
- **Cek generalisasi (`VALID` vs `TEST`):** Accuracy `0.8272` → `0.8183` (`-0.0089`) dan F1-Macro `0.8053` → `0.7967` (`-0.0086`).
- **Waktu inferensi lokal:** pemuatan model `~1,29 detik` (`89,19 MB`, di-cache oleh Streamlit), inferensi `~46,4–68,4 ms/gambar`.

### 2. Ablation Study Baseline (Split `VALID`)

| Mode Fitur | Dimensi | Kernel | Accuracy | F1-Macro | F1-Weighted |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `hog_only` | 3.780 | Linear | 0.5415 | 0.5147 | 0.5394 |
| `hog_only` | 3.780 | RBF | 0.6912 | 0.6728 | 0.6929 |
| `color_only` | 130 | Linear | 0.8246 | 0.8046 | 0.8262 |
| `color_only` | 130 | RBF | 0.9016 | 0.8892 | 0.9022 |
| `hog_color` | 3.910 | Linear | 0.7382 | 0.7113 | 0.7374 |
| `hog_color` | 3.910 | RBF | 0.7990 | 0.7789 | 0.8022 |

> **Temuan Riset & Pola Error:**
> 1. Pada baseline gabungan `hog_color`, `3.780` fitur HOG mendominasi perhitungan jarak kernel RBF setelah `StandardScaler` dibanding `130` fitur warna, sehingga `color_only` justru lebih unggul pada eksperimen baseline dan model gabungan mengalami *overfitting* (`Train F1 = 0.9998` vs `CV F1 = 0.7740`). Pada versi selanjutnya, reduksi dimensi `PCA` khusus blok HOG dan pembobotan fitur (*FeatureUnion*) berpotensi meningkatkan akurasi sekaligus memangkas ukuran model.
> 2. Sebanyak `78` kasus kesalahan terbesar (`~60,5%` dari total error `TEST`) terjadi antar kelas **`Boron`, `Kalium`, dan `Mg`** (`Kalium → Mg`: 25, `Boron → Mg`: 18, `Boron → Kalium`: 14, `Mg → Kalium`: 14, `Mg → Boron`: 7) akibat kemiripan profil warna kekuningan.

---

## Struktur Proyek

```text
Palmora-AI/
├── .streamlit/
│   └── config.toml                 # Tema Streamlit (#1B4332)
├── assets/
│   ├── eda/                        # Grafik EDA, preview preprocessing & HOG
│   └── evaluation/                 # Confusion matrix, ROC, ablation, error analysis
├── data/
│   ├── raw/                        # Dataset asli Roboflow (di-ignore Git)
│   └── processed/                  # Hasil crop daun tunggal, metadata.csv & cache .npz
├── models/
│   ├── svm_model.pkl               # Artefak Pipeline SVM + Kalibrator (89.19 MB)
│   ├── training_summary.json       # Rekap eksperimen training & tuning
│   └── evaluation_results.json     # Metrik resmi evaluasi TEST untuk Streamlit
├── notebooks/
│   ├── inspect_dataset.py          # Inspeksi struktur dataset Roboflow
│   └── exploration.py              # Skrip Exploratory Data Analysis (EDA)
├── src/
│   ├── prepare_dataset.py          # Konversi bounding box -> crop daun tunggal
│   ├── preprocessing.py            # Auto-orientasi, resize 64x128 & blur Gaussian
│   ├── feature_extraction.py       # Ekstraksi HOG + Histogram & Moments warna
│   ├── train.py                    # Ablation, GridSearchCV & Platt Scaling
│   ├── evaluate.py                 # Evaluasi akhir TEST & pembuatan grafik
│   └── prediction.py               # Backend inferensi & info agronomis UI
├── app.py                          # Aplikasi web Streamlit multi-halaman
├── requirements.txt                # Daftar dependensi Python
├── .gitignore
└── README.md