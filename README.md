# Palmora AI — Intelligent Palm Leaf Health Detection

<p align="center">
  <a href="https://palmora-ai-ydhgtr.streamlit.app/">
    <img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open in Streamlit" />
  </a>
</p>

<p align="center">
  <img src="assets/palm_leaf_classes_banner.png" alt="Ilustrasi 5 Kelas Kondisi Daun Kelapa Sawit — Palmora AI" width="100%" />
</p>

> **Live Demo Aplikasi:** [https://palmora-ai-ydhgtr.streamlit.app/](https://palmora-ai-ydhgtr.streamlit.app/)

**Palmora AI** adalah aplikasi web berbasis **Classical Machine Learning** untuk mendeteksi kondisi kesehatan dan indikasi defisiensi unsur hara daun kelapa sawit (**Healthy, Nitrogen, Kalium, Mg, Boron**) menggunakan **Support Vector Machine (SVM)** dengan kombinasi fitur **Histogram of Oriented Gradients (HOG)** dan **Fitur Warna (HSV/RGB)** di atas **Scikit-learn** dan **Streamlit**.

Seluruh pipeline dibangun murni menggunakan pendekatan *Computer Vision* & *Machine Learning* klasik (tanpa Deep Learning, CNN, TensorFlow, PyTorch, maupun YOLO).

---

## Diagram Arsitektur Model & Pipeline

```mermaid
flowchart LR
    A["Citra Input Daun<br/>(RGB / Upload User)"] --> B["Preprocessing<br/>• EXIF Transpose<br/>• Auto-Orient 90° (Portrait)<br/>• Resize 64×128"]
    B --> C1["Grayscale +<br/>Gaussian Blur 3×3"]
    B --> C2["RGB & HSV<br/>uint8 (64×128)"]
    C1 --> D1["Ekstraksi HOG<br/>(3.780 fitur)"]
    C2 --> D2["Color Histogram HSV+RGB (112)<br/>& Color Moments (18)"]
    D1 --> E["Feature Vector Gabungan<br/>hog_color (3.910 fitur)"]
    D2 --> E
    E --> F["Pipeline Scikit-learn<br/>1. StandardScaler<br/>2. SVC (Kernel RBF, C=5.0,<br/>gamma='scale', balanced)"]
    F --> G1["Prediksi Kelas Utama<br/>(Raw SVM Pipeline)"]
    F --> G2["Platt Scaling Calibration<br/>(FrozenEstimator + Sigmoid<br/>pada split VALID)"]
    G1 --> H["Output Palmora AI<br/>5 Kelas + Probabilitas +<br/>Visualisasi HOG & Rekomendasi"]
    G2 --> H
```

### Ringkasan Konfigurasi Teknis

| Komponen | Spesifikasi Aktual |
| :--- | :--- |
| **Dataset Asal** | Roboflow *Palm Oil Leaf Disease Using CV* (v1) — 7.088 foto asal unik |
| **Konversi Data** | Bounding box di-crop (padding 5%) menghasilkan **7.863 sampel daun tunggal** (*zero leakage* antar split) |
| **Preprocessing** | Auto-orientasi *portrait*, resize `64×128` (`INTER_AREA`/`INTER_CUBIC`), blur Gaussian `3×3` untuk HOG |
| **Ekstraksi Fitur** | **3.910 fitur (`hog_color`)**: HOG (`3.780`) + Histogram HSV/RGB (`112`) + Color Moments (`18`) |
| **Model Utama** | `Pipeline(StandardScaler + SVC(kernel='rbf', C=5.0, gamma='scale', class_weight='balanced'))` |
| **Validasi & Tuning** | `GridSearchCV` + `StratifiedGroupKFold` (`3 fold`, grup `source_image`, metrik `f1_macro`) |
| **Kalibrasi Probabilitas** | *Platt Scaling* (`FrozenEstimator` + `sigmoid`) pada split `valid` |
| **Deployment** | Streamlit Community Cloud ([palmora-ai-ydhgtr.streamlit.app](https://palmora-ai-ydhgtr.streamlit.app/)) |

---

## Dataset & Visualisasi EDA

| Kelas | Train | Valid | Test | Total | Persentase |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Boron** | 714 | 145 | 92 | 951 | 12,09% |
| **Healthy** | 1.540 | 299 | 181 | 2.020 | 25,69% |
| **Kalium** | 1.143 | 222 | 134 | 1.499 | 19,06% |
| **Mg** | 1.230 | 246 | 137 | 1.613 | 20,51% |
| **Nitrogen** | 1.357 | 257 | 166 | 1.780 | 22,64% |
| **Total** | **5.984** | **1.169** | **710** | **7.863** | **100,00%** |

| Distribusi Kelas & Split | Contoh Potongan Daun Asli (Dataset) |
| :---: | :---: |
| ![Distribusi Kelas](assets/eda/class_distribution.png) | ![Sampel Dataset](assets/eda/sample_images.png) |

| Dimensi & Rasio Aspek Crop | Profil Warna RGB & HSV |
| :---: | :---: |
| ![Dimensi Crop](assets/eda/crop_dimensions.png) | ![Profil Warna](assets/eda/color_profile.png) |

| Tahapan Preprocessing (`64×128`) | Visualisasi Gradien HOG & Histogram Hue |
| :---: | :---: |
| ![Preview Preprocessing](assets/eda/preprocessing_preview.png) | ![Preview Fitur HOG](assets/eda/hog_feature_preview.png) |

---

## Evaluasi Model & Confusion Matrix (`TEST` — 710 Sampel Murni)

### 1. Ringkasan Metrik Utama

| Metrik (Raw SVM Pipeline) | Nilai |
| :--- | ---: |
| **Accuracy** | **81,83%** (`0.8183`) |
| **Precision (Macro / Weighted)** | `0.8019` / `0.8212` |
| **Recall (Macro / Weighted)** | `0.7940` / `0.8183` |
| **F1-Score (Macro / Weighted)** | **`0.7967`** / `0.8187` |
| **ROC-AUC Macro (OvR, Calibrated)** | **`0.9293`** |
| **Multi-class Log Loss / Brier Score** | `0.7713` / `0.3218` |
| **Kesepakatan Raw vs Calibrated** | `99,86%` (`709/710` sampel) |
| **Support Vectors** | `5.395 / 5.984` (`90,2%`) |

### 2. Confusion Matrix

![Confusion Matrix Data TEST](assets/evaluation/confusion_matrix.png)

### 3. Metrik per Kelas & Kurva ROC

| Kelas | Precision | Recall | F1-Score | Support | ROC-AUC (OvR) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Boron** | 0.7250 | 0.6304 | 0.6744 | 92 | 0.9124 |
| **Healthy** | 0.9441 | 0.9337 | 0.9389 | 181 | 0.9764 |
| **Kalium** | 0.7348 | 0.7239 | 0.7293 | 134 | 0.9053 |
| **Mg** | 0.6731 | 0.7664 | 0.7167 | 137 | 0.8894 |
| **Nitrogen** | 0.9325 | 0.9157 | 0.9240 | 166 | 0.9628 |

| Metrik Precision, Recall & F1 per Kelas | Kurva ROC One-vs-Rest |
| :---: | :---: |
| ![Metrik per Kelas](assets/evaluation/per_class_metrics.png) | ![Kurva ROC](assets/evaluation/roc_curves.png) |

### 4. Ablation Study, Hyperparameter Tuning & Analisis Error

| Mode Fitur | Dimensi | Kernel | Accuracy (VALID) | F1-Macro (VALID) | F1-Weighted (VALID) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `hog_only` | 3.780 | Linear | 0.5415 | 0.5147 | 0.5394 |
| `hog_only` | 3.780 | RBF | 0.6912 | 0.6728 | 0.6929 |
| `color_only` | 130 | Linear | 0.8246 | 0.8046 | 0.8262 |
| `color_only` | 130 | RBF | 0.9016 | 0.8892 | 0.9022 |
| `hog_color` | 3.910 | Linear | 0.7382 | 0.7113 | 0.7374 |
| `hog_color` | 3.910 | RBF | 0.7990 | 0.7789 | 0.8022 |

![Ablation Study dan Tuning GridSearchCV](assets/evaluation/ablation_and_tuning.png)

![Analisis Error Data TEST](assets/evaluation/error_analysis.png)

> **Catatan Analisis & Peluang Pengembangan:**
> 1. **Generalisasi stabil:** selisih `VALID` (`82,72%`) dan `TEST` (`81,83%`) hanya `-0,89%`, menandakan evaluasi bebas kebocoran data.
> 2. **Pola kesalahan utama:** 5 pasangan salah klasifikasi terbanyak (`Kalium → Mg`: 25, `Boron → Mg`: 18, `Boron → Kalium`: 14, `Mg → Kalium`: 14, `Mg → Boron`: 7) menyumbang sekitar `60,5%` dari total error akibat kemiripan warna klorosis.
> 3. **Potensi versi lanjutan:** pada baseline `VALID`, `color_only` (130 fitur) mengungguli gabungan `hog_color` (3.910 fitur) karena dimensi HOG mendominasi jarak kernel RBF setelah `StandardScaler`. Reduksi dimensi `PCA` pada blok HOG + pembobotan fitur (`FeatureUnion`) dapat menjadi fokus pengembangan versi berikutnya.

---

## Struktur Proyek

```text
Palmora-AI/
├── .streamlit/
│   └── config.toml                 # Tema Streamlit (#1B4332)
├── assets/
│   ├── palm_leaf_classes_banner.png # Ilustrasi 5 kelas kondisi daun
│   ├── eda/                        # Grafik EDA, preview preprocessing & HOG
│   └── evaluation/                 # Confusion matrix, ROC, ablation, error analysis
├── data/
│   ├── raw/                        # Dataset asli Roboflow (di-ignore Git)
│   └── processed/                  # Metadata & hasil crop daun tunggal
├── models/
│   ├── svm_model.pkl               # Artefak Pipeline SVM + Kalibrator (Git LFS)
│   ├── training_summary.json       # Rekap eksperimen training & tuning
│   └── evaluation_results.json     # Metrik resmi evaluasi TEST untuk Streamlit
├── notebooks/
│   ├── inspect_dataset.py          # Inspeksi struktur dataset Roboflow
│   └── exploration.py              # Exploratory Data Analysis (EDA)
├── src/
│   ├── __init__.py
│   ├── prepare_dataset.py          # Konversi bounding box -> crop daun tunggal
│   ├── preprocessing.py            # Auto-orientasi, resize 64x128 & blur Gaussian
│   ├── feature_extraction.py       # Ekstraksi HOG + Histogram & Moments warna
│   ├── train.py                    # Ablation, GridSearchCV & Platt Scaling
│   ├── evaluate.py                 # Evaluasi akhir TEST & pembuatan grafik
│   └── prediction.py               # Backend inferensi & panduan agronomis UI
├── app.py                          # Aplikasi web Streamlit multi-halaman
├── requirements.txt                # Dependensi Python (headless OpenCV)
├── .gitattributes                  # Konfigurasi Git LFS untuk models/*.pkl
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Lokal (Windows PowerShell)

```powershell
# 1. Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Instal dependensi
python -m pip install -r requirements.txt

# 3. Jalankan aplikasi web Streamlit
streamlit run app.py
```

---

## Catatan Penggunaan & Batasan

- Model dilatih pada potongan **satu helai daun**, bukan foto satu pohon penuh atau citra udara/drone.
- Probabilitas terkalibrasi bersifat **estimasi statistik untuk skrining visual awal**, bukan pengganti uji jaringan daun (*Leaf Sampling Unit* / LSU) atau diagnosis laboratorium agronomis.