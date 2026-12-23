import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.prediction import (
    CLASS_INFO,
    PalmoraPredictor,
    load_evaluation_results,
)

# Path utama proyek
METADATA_PATH = Path("data/processed/metadata.csv")
EDA_DIR = Path("assets/eda")
EVAL_DIR = Path("assets/evaluation")

# Konfigurasi halaman (tanpa emoji berlebih agar bernuansa SaaS bersih)
st.set_page_config(
    page_title="Palmora AI — Palm Leaf Health Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# CUSTOM CSS — Agricultural Tech Minimalist SaaS (#1B4332)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: #F6F8F7;
    color: #14261E;
}

/* Header transparan agar tombol toggle sidebar tetap dapat diakses */
header[data-testid="stHeader"] {
    background-color: rgba(246, 248, 247, 0.85);
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8E5;
}

.brand-box {
    padding: 0.4rem 0 1rem 0;
    border-bottom: 1px solid #E6ECE9;
    margin-bottom: 1rem;
}

.brand-eyebrow {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #40916C;
    margin-bottom: 0.15rem;
}

.brand-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #1B4332;
    line-height: 1.15;
    margin: 0;
}

.brand-sub {
    font-size: 0.80rem;
    color: #5C6F66;
    margin-top: 0.25rem;
}

.sidebar-meta {
    background-color: #F3F7F4;
    border: 1px solid #DCE7E1;
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
    margin-top: 1.25rem;
    font-size: 0.78rem;
    color: #364B42;
    line-height: 1.55;
}

.sidebar-meta strong {
    color: #1B4332;
}

/* Hero banner */
.hero-card {
    background: linear-gradient(135deg, #1B4332 0%, #245740 100%);
    border-radius: 14px;
    padding: 1.65rem 2rem;
    color: #FFFFFF;
    margin-bottom: 1.4rem;
    box-shadow: 0 4px 16px rgba(27, 67, 50, 0.12);
}

.hero-tag {
    display: inline-block;
    background-color: rgba(216, 243, 220, 0.16);
    border: 1px solid rgba(216, 243, 220, 0.35);
    color: #D8F3DC;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.65rem;
}

.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}

.hero-desc {
    font-size: 0.93rem;
    color: #E2EFE7;
    margin: 0;
    max-width: 760px;
    line-height: 1.55;
}

/* Generic white cards */
.palm-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 12px;
    padding: 1.25rem 1.35rem;
    box-shadow: 0 1px 3px rgba(20, 38, 30, 0.04);
    margin-bottom: 1rem;
}

.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #40916C;
    margin-bottom: 0.25rem;
}

.card-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #14261E;
    margin: 0 0 0.65rem 0;
}

/* KPI grid cards */
.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-top: 3px solid #1B4332;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    box-shadow: 0 1px 3px rgba(20, 38, 30, 0.04);
    height: 100%;
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 500;
    color: #5C6F66;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #1B4332;
    line-height: 1.2;
}

.kpi-note {
    font-size: 0.74rem;
    color: #6B7F75;
    margin-top: 0.25rem;
}

/* Prediction result card */
.result-card {
    background-color: #FFFFFF;
    border: 1px solid #DCE7E1;
    border-left: 5px solid #1B4332;
    border-radius: 12px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 2px 10px rgba(27, 67, 50, 0.05);
    margin-bottom: 1rem;
}

.pill-badge {
    display: inline-block;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
    margin-right: 0.4rem;
}

.result-class {
    font-size: 1.6rem;
    font-weight: 700;
    color: #14261E;
    margin: 0.55rem 0 0.35rem 0;
    line-height: 1.2;
}

.result-summary {
    font-size: 0.90rem;
    color: #465B51;
    line-height: 1.55;
    margin: 0 0 0.9rem 0;
}

.result-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 1.25rem;
    border-top: 1px solid #E9EFEC;
    padding-top: 0.85rem;
}

.rm-item {
    min-width: 110px;
}

.rm-label {
    font-size: 0.72rem;
    color: #6B7F75;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.rm-val {
    font-size: 1.15rem;
    font-weight: 700;
    color: #1B4332;
}

/* Probability bars */
.prob-row {
    margin-bottom: 0.7rem;
}

.prob-header {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    margin-bottom: 0.25rem;
    color: #21352C;
}

.prob-track {
    width: 100%;
    height: 9px;
    background-color: #EAF0ED;
    border-radius: 999px;
    overflow: hidden;
}

.prob-fill {
    height: 100%;
    border-radius: 999px;
}

/* Callout boxes */
.callout-warn {
    background-color: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    border-radius: 9px;
    padding: 0.85rem 1rem;
    font-size: 0.85rem;
    color: #78350F;
    line-height: 1.5;
    margin-bottom: 0.9rem;
}

.callout-info {
    background-color: #EDF6F0;
    border: 1px solid #CCE3D5;
    border-left: 4px solid #2D6A4F;
    border-radius: 9px;
    padding: 0.85rem 1rem;
    font-size: 0.83rem;
    color: #1E3A2D;
    line-height: 1.5;
    margin-top: 0.75rem;
}

/* Pipeline flow cards on About page */
.flow-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.7rem;
    margin: 0.8rem 0 1.2rem 0;
}

.flow-step {
    background-color: #FFFFFF;
    border: 1px solid #DCE7E1;
    border-top: 3px solid #2D6A4F;
    border-radius: 10px;
    padding: 0.9rem;
}

.flow-num {
    font-size: 0.7rem;
    font-weight: 700;
    color: #40916C;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.flow-name {
    font-size: 0.92rem;
    font-weight: 600;
    color: #14261E;
    margin: 0.25rem 0 0.2rem 0;
}

.flow-detail {
    font-size: 0.77rem;
    color: #5C6F66;
    line-height: 1.4;
}

/* File uploader polish */
div[data-testid="stFileUploader"] section {
    background-color: #FFFFFF;
    border: 1.5px dashed #B7CEC2;
    border-radius: 12px;
    padding: 1rem;
}

/* Subtle tabs */
button[data-baseweb="tab"] {
    font-weight: 500;
    font-size: 0.88rem;
}

/* Metadata strip under preview image */
.meta-strip {
    background-color: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 9px;
    padding: 0.65rem 0.9rem;
    font-size: 0.79rem;
    color: #465B51;
    margin-top: 0.5rem;
    line-height: 1.5;
}

.meta-strip strong {
    color: #1B4332;
}

.list-clean {
    margin: 0.35rem 0 0.8rem 0;
    padding-left: 1.15rem;
    font-size: 0.87rem;
    color: #364B42;
    line-height: 1.6;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# RESOURCE & DATA LOADERS (CACHED)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model SVM Palmora AI...")
def get_predictor() -> PalmoraPredictor:
    return PalmoraPredictor()


@st.cache_data
def get_eval_data() -> dict | None:
    return load_evaluation_results()


@st.cache_data
def get_metadata_df() -> pd.DataFrame | None:
    if not METADATA_PATH.exists():
        return None
    return pd.read_csv(METADATA_PATH)


# ---------------------------------------------------------------------------
# UI HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def render_hero(tag: str, title: str, desc: str):
    st.markdown(
        f'<div class="hero-card">'
        f'<div class="hero-tag">{html.escape(tag)}</div>'
        f'<h1 class="hero-title">{html.escape(title)}</h1>'
        f'<p class="hero-desc">{html.escape(desc)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = ""):
    note_html = f'<div class="kpi-note">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'{note_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_probability_bars(top_predictions: list[dict], predicted_class: str):
    rows_html = []
    for item in top_predictions:
        cname = item["class_name"]
        dname = item["display_name"]
        pct = float(item["probability_pct"])
        is_top = cname == predicted_class
        bar_color = "#1B4332" if is_top else "#95B8A6"
        weight = "600" if is_top else "400"
        rows_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-header">'
            f'<span style="font-weight:{weight};">{html.escape(dname)}</span>'
            f'<span style="font-weight:600;color:#1B4332;">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{max(pct, 1.2):.2f}%;background-color:{bar_color};"></div>'
            f'</div>'
            f'</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_hue_histogram(hue_hist: np.ndarray, hue_bins: int):
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bins_x = np.arange(hue_bins)
    ax.bar(bins_x, hue_hist, color="#2D6A4F", width=0.82, edgecolor="none")

    peak_bin = int(np.argmax(hue_hist))
    peak_hue = peak_bin * (180.0 / hue_bins)
    ax.set_title(
        f"Histogram Kanal Hue (32 Bin · Puncak ~{peak_hue:.0f}° pada skala 0-179)",
        fontsize=9.2,
        fontweight="bold",
        color="#14261E",
        pad=10,
    )
    ax.set_xlabel("Indeks Bin Hue (OpenCV 0-179)", fontsize=8.2, color="#465B51")
    ax.set_ylabel("Proporsi Piksel", fontsize=8.2, color="#465B51")
    ax.set_xlim(-0.5, hue_bins - 0.5)
    ax.set_ylim(0, max(0.25, float(hue_hist.max()) * 1.18))
    ax.grid(axis="y", linestyle="--", color="#E5EBE8", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DCE7E1")
    ax.spines["bottom"].set_color("#DCE7E1")
    ax.tick_params(labelsize=7.5, colors="#465B51")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_image_if_exists(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"File visualisasi `{path.as_posix()}` belum ditemukan.")


def get_sample_test_paths(df: pd.DataFrame | None, class_names: list[str]) -> dict[str, str]:
    if df is None or "split" not in df.columns or "filepath" not in df.columns:
        return {}
    test_df = df[df["split"] == "test"]
    samples = {}
    for cname in class_names:
        sub = test_df[test_df["label"] == cname]
        if len(sub) > 0:
            candidate = str(sub.iloc[0]["filepath"])
            if Path(candidate).exists():
                samples[cname] = candidate
    return samples


# ---------------------------------------------------------------------------
# PAGE 1: DETEKSI DAUN
# ---------------------------------------------------------------------------
def page_detection(predictor: PalmoraPredictor, meta_df: pd.DataFrame | None):
    info = predictor.get_model_info()
    render_hero(
        tag="Classical ML · SVM RBF · HOG + Color (3,910 Features)",
        title="Palmora AI — Intelligent Palm Leaf Health Detection",
        desc=(
            "Unggah satu citra potongan daun kelapa sawit untuk mendeteksi kondisi sehat "
            "atau indikasi defisiensi hara (Boron, Kalium, Magnesium, Nitrogen) menggunakan "
            "pipeline Support Vector Machine terkalibrasi."
        ),
    )

    col_ctrl, _ = st.columns([1.4, 1.0])
    with col_ctrl:
        input_mode = st.radio(
            "Sumber Citra",
            ["Unggah Foto Daun", "Uji Cepat Sampel TEST"],
            horizontal=True,
            label_visibility="collapsed",
        )

    image_payload = None
    source_name = ""

    if input_mode == "Unggah Foto Daun":
        uploaded = st.file_uploader(
            "Pilih gambar helaian daun kelapa sawit (JPG, JPEG, PNG, atau WEBP — disarankan fokus satu daun)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image_payload = uploaded.getvalue()
            source_name = uploaded.name
    else:
        sample_map = get_sample_test_paths(meta_df, info["class_names"])
        if not sample_map:
            st.warning("Data sampel TEST dari `data/processed/metadata.csv` tidak tersedia.")
        else:
            s_col1, s_col2 = st.columns([1.2, 2.0])
            with s_col1:
                chosen_class = st.selectbox(
                    "Pilih kelas sampel TEST (label aktual untuk uji demo):",
                    list(sample_map.keys()),
                )
            with s_col2:
                st.caption(
                    "Sampel diambil dari split `test` yang tidak pernah digunakan "
                    "saat pelatihan, seleksi fitur, maupun tuning model SVM."
                )
                sample_sub = meta_df[
                    (meta_df["split"] == "test") & (meta_df["label"] == chosen_class)
                ]
                sample_idx = st.slider(
                    "Nomor indeks sampel",
                    min_value=1,
                    max_value=min(15, len(sample_sub)),
                    value=1,
                )
            picked_row = sample_sub.iloc[sample_idx - 1]
            fp = Path(str(picked_row["filepath"]))
            if fp.exists():
                image_payload = str(fp)
                source_name = f"Sampel TEST [{chosen_class}] — {fp.name}"

    if image_payload is None:
        st.markdown(
            '<div class="palm-card">'
            '<div class="section-label">Panduan Singkat Pengambilan Foto</div>'
            '<div class="card-title">Agar hasil deteksi SVM lebih akurat</div>'
            '<ul class="list-clean">'
            '<li>Fokuskan kamera pada <strong>satu helai daun</strong> (minimalkan latar belakang tanah atau pelepah lain).</li>'
            '<li>Gunakan pencahayaan alami yang merata dan hindari bayangan tajam atau pantulan cahaya berlebih.</li>'
            '<li>Orientasi foto bebas (potret atau lanskap) karena sistem menerapkan <strong>auto-orientasi 90°</strong> secara otomatis.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    try:
        with st.spinner("Menjalankan preprocessing, ekstraksi HOG + Warna, dan inferensi SVM..."):
            result = predictor.predict(image_payload)
    except ValueError as err:
        st.error(f"Input gambar tidak dapat diproses: {err}")
        return
    except Exception as exc:
        st.error(f"Terjadi kendala saat menjalankan prediksi: {exc}")
        return

    cls_info = result["class_info"]
    meta = result["metadata"]
    stats = result["image_stats"]
    accent = cls_info.get("accent_color", "#1B4332")
    badge_bg = cls_info.get("badge_bg", "#D8F3DC")
    badge_text = cls_info.get("badge_text", "#1B4332")

    # Baris Utama: Preview Kiri | Kartu Hasil Kanan
    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.image(
            result["visuals"]["original_rgb"],
            caption=f"Citra Input: {source_name}",
            use_container_width=True,
        )
        rot_note = "Diputar 90° ke portrait" if meta["was_rotated"] else "Tetap portrait"
        orig_w, orig_h = meta["original_size"]
        fin_w, fin_h = meta["final_size"]
        st.markdown(
            f'<div class="meta-strip">'
            f'<strong>Dimensi Asli:</strong> {orig_w}×{orig_h} px &nbsp;·&nbsp; '
            f'<strong>Resize Model:</strong> {fin_w}×{fin_h} px ({rot_note})<br>'
            f'<strong>Fitur:</strong> {meta["feature_dim"]:,} ({html.escape(meta["feature_mode"])}) &nbsp;·&nbsp; '
            f'<strong>Waktu Inferensi:</strong> {meta["inference_time_ms"]:.1f} ms'
            f'</div>',
            unsafe_allow_html=True,
        )

    with right_col:
        level_colors = {
            "Tinggi": ("#D8F3DC", "#1B4332"),
            "Sedang": ("#FEF3C7", "#92400E"),
            "Rendah": ("#FFE4E6", "#9F1239"),
        }
        lvl_bg, lvl_txt = level_colors.get(result["confidence_level"], ("#EDF2F7", "#334155"))

        st.markdown(
            f'<div class="result-card" style="border-left-color:{accent};">'
            f'<span class="pill-badge" style="background:{badge_bg};color:{badge_text};">'
            f'{html.escape(cls_info.get("status", "Hasil Deteksi"))}</span>'
            f'<span class="pill-badge" style="background:{lvl_bg};color:{lvl_txt};">'
            f'Keyakinan {html.escape(result["confidence_level"])}</span>'
            f'<div class="result-class">{html.escape(cls_info.get("display_name", result["predicted_class"]))}</div>'
            f'<p class="result-summary">{html.escape(cls_info.get("summary", ""))}</p>'
            f'<div class="result-metrics">'
            f'<div class="rm-item"><div class="rm-label">Est. Probabilitas</div>'
            f'<div class="rm-val">{result["confidence_pct"]:.2f}%</div></div>'
            f'<div class="rm-item"><div class="rm-label">Margin Top-1 vs Top-2</div>'
            f'<div class="rm-val">{result["top1_top2_margin"] * 100:.1f}%</div></div>'
            f'<div class="rm-item"><div class="rm-label">Prediksi Raw SVM</div>'
            f'<div class="rm-val">{html.escape(result["predicted_class"])}</div></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if result["ambiguity_note"]:
            st.markdown(
                f'<div class="callout-warn"><strong>Catatan Verifikasi:</strong> '
                f'{html.escape(result["ambiguity_note"])}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="callout-info">'
            '<strong>Catatan Metodologis:</strong> Persentase probabilitas berasal dari '
            'kalibrasi statistik (<em>Platt Scaling</em>) atas jarak margin SVM dan berfungsi '
            'sebagai <strong>skrining visual awal</strong>, bukan pengganti analisis jaringan daun '
            '(<em>Leaf Sampling Unit</em> / LSU) atau diagnosis agronomis di laboratorium.'
            '</div>',
            unsafe_allow_html=True,
        )

    st.write("")

    # Baris Detail: Tab Probabilitas/Rekomendasi & Inspeksi Fitur
    tab_diag, tab_feat, tab_tech = st.tabs([
        "Distribusi Probabilitas & Rekomendasi",
        "Inspeksi Fitur (Preprocessing, HOG & Warna)",
        "Detail Teknis Prediksi SVM",
    ])

    with tab_diag:
        p_col, r_col = st.columns([1.05, 1.15], gap="large")
        with p_col:
            st.markdown(
                '<div class="palm-card">'
                '<div class="section-label">Probabilitas Terkalibrasi</div>'
                '<div class="card-title">Distribusi Keyakinan 5 Kelas</div>',
                unsafe_allow_html=True,
            )
            render_probability_bars(result["top_predictions"], result["predicted_class"])
            st.markdown("</div>", unsafe_allow_html=True)

        with r_col:
            sym_html = "".join(f"<li>{html.escape(s)}</li>" for s in cls_info.get("symptoms", []))
            rec_html = "".join(f"<li>{html.escape(r)}</li>" for r in cls_info.get("recommendations", []))
            note_text = html.escape(cls_info.get("nutrient_note", ""))
            st.markdown(
                f'<div class="palm-card">'
                f'<div class="section-label">Panduan Agronomis</div>'
                f'<div class="card-title">Gejala Umum & Tindak Lanjut</div>'
                f'<div style="font-size:0.80rem;font-weight:600;color:#1B4332;margin-top:0.2rem;">Ciri Visual Terkait</div>'
                f'<ul class="list-clean">{sym_html}</ul>'
                f'<div style="font-size:0.80rem;font-weight:600;color:#1B4332;">Rekomendasi Langkah Awal</div>'
                f'<ul class="list-clean">{rec_html}</ul>'
                f'<div style="font-size:0.80rem;color:#52665D;border-top:1px solid #E9EFEC;padding-top:0.55rem;">'
                f'<strong>Catatan Hara:</strong> {note_text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with tab_feat:
        st.caption(
            "Menampilkan bagaimana citra input diproses sebelum dibaca oleh model Support Vector Machine "
            "(tanpa Deep Learning)."
        )
        v1, v2, v3 = st.columns(3)
        with v1:
            st.image(
                result["visuals"]["preprocessed_rgb"],
                caption="1. RGB Resize 64×128 (Auto-Orient)",
                use_container_width=True,
            )
        with v2:
            gray_u8 = np.clip(result["visuals"]["gray_hog"] * 255.0, 0, 255).astype(np.uint8)
            st.image(
                gray_u8,
                caption="2. Grayscale + Gaussian Blur (Input HOG)",
                use_container_width=True,
            )
        with v3:
            if result["visuals"]["hog_rgb"] is not None:
                st.image(
                    result["visuals"]["hog_rgb"],
                    caption="3. Peta Gradien HOG (3,780 Fitur)",
                    use_container_width=True,
                )

        st.write("")
        h_col, s_col = st.columns([1.4, 1.0], gap="large")
        with h_col:
            render_hue_histogram(stats["hue_hist"], stats["hue_bins"])
        with s_col:
            st.markdown(
                '<div class="section-label">Statistik Warna Rata-rata (RGB & HSV)</div>',
                unsafe_allow_html=True,
            )
            stats_df = pd.DataFrame([
                {"Kanal": "Red (R)", "Rentang": "0-255", "Rata-rata": stats["mean_r"]},
                {"Kanal": "Green (G)", "Rentang": "0-255", "Rata-rata": stats["mean_g"]},
                {"Kanal": "Blue (B)", "Rentang": "0-255", "Rata-rata": stats["mean_b"]},
                {"Kanal": "Hue (H)", "Rentang": "0-179", "Rata-rata": stats["mean_h"]},
                {"Kanal": "Saturation (S)", "Rentang": "0-255", "Rata-rata": stats["mean_s"]},
                {"Kanal": "Value (V)", "Rentang": "0-255", "Rata-rata": stats["mean_v"]},
            ])
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

    with tab_tech:
        st.markdown(
            f"- **Konsistensi Prediksi Raw vs Kalibrasi:** "
            f"`{'Selaras' if result['raw_calibrated_match'] else 'Berbeda (Kasus Batas)'}` "
            f"(Raw SVM: `{result['predicted_class']}` | Top-1 Probabilitas: `{result['calibrated_top_class']}`)\n"
            f"- **Total Dimensi Fitur Masuk ke Scaler:** `{meta['feature_dim']:,}` fitur (`{meta['feature_mode']}`)\n"
            f"- **Waktu Inferensi Total:** `{meta['inference_time_ms']:.1f} ms`"
        )
        if result["decision_scores"]:
            ds_df = pd.DataFrame([
                {"Kelas": k, "Skor Decision Function (Margin)": v}
                for k, v in sorted(result["decision_scores"].items(), key=lambda x: x[1], reverse=True)
            ])
            st.dataframe(ds_df, use_container_width=True, hide_index=True)
            st.caption(
                "Catatan: Nilai decision function merupakan skor margin internal SVM (bukan probabilitas)."
            )


# ---------------------------------------------------------------------------
# PAGE 2: PERFORMA MODEL
# ---------------------------------------------------------------------------
def page_performance(eval_data: dict | None):
    render_hero(
        tag="Evaluasi Akhir pada Data TEST (710 Sampel Murni)",
        title="Performa & Analisis Model SVM",
        desc=(
            "Seluruh metrik dan visualisasi di halaman ini dibaca langsung dari hasil evaluasi "
            "resmi `models/evaluation_results.json` menggunakan data uji yang tidak pernah "
            "disentuh selama pelatihan maupun tuning."
        ),
    )

    if eval_data is None:
        st.error(
            "File `models/evaluation_results.json` tidak ditemukan. "
            "Jalankan `python src/evaluate.py` terlebih dahulu."
        )
        return

    raw_m = eval_data["raw_svm_test_metrics"]
    cal_m = eval_data["calibrated_test_metrics"]
    sv_info = eval_data.get("support_vectors", {})
    vt = eval_data.get("valid_vs_test_comparison", {})

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy (TEST)", f"{raw_m['accuracy'] * 100:.2f}%", f"{eval_data['test_samples']} sampel uji")
    with k2:
        render_kpi_card("F1-Macro (TEST)", f"{raw_m['f1_macro']:.4f}", "Adil lintas kelas")
    with k3:
        render_kpi_card("F1-Weighted (TEST)", f"{raw_m['f1_weighted']:.4f}", "Berbobot support")
    with k4:
        render_kpi_card("ROC-AUC Macro", f"{cal_m['roc_auc_ovr_macro']:.4f}", "One-vs-Rest (Cal)")
    with k5:
        sv_pct = sv_info.get("support_vector_ratio_pct", 0.0)
        sv_tot = sv_info.get("total_support_vectors", 0)
        sv_tr = sv_info.get("train_samples", 0)
        render_kpi_card("Support Vectors", f"{sv_pct:.1f}%", f"{sv_tot:,} / {sv_tr:,} train")

    st.write("")

    # Generalization & Calibration Row
    g_col, c_col = st.columns(2, gap="medium")
    with g_col:
        gen_df = pd.DataFrame([
            {
                "Metrik": "Accuracy",
                "VALID": f"{vt.get('valid_accuracy', 0):.4f}",
                "TEST": f"{vt.get('test_accuracy', 0):.4f}",
                "Selisih (TEST - VALID)": f"{vt.get('accuracy_diff', 0):+.4f}",
            },
            {
                "Metrik": "F1-Macro",
                "VALID": f"{vt.get('valid_f1_macro', 0):.4f}",
                "TEST": f"{vt.get('test_f1_macro', 0):.4f}",
                "Selisih (TEST - VALID)": f"{vt.get('f1_macro_diff', 0):+.4f}",
            },
        ])
        st.markdown(
            '<div class="section-label">Cek Generalisasi</div>'
            '<div class="card-title">Perbandingan VALID vs TEST</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(gen_df, use_container_width=True, hide_index=True)

    with c_col:
        agree_pct = eval_data.get("decision_agreement_raw_vs_calibrated", 0.0) * 100.0
        cal_df = pd.DataFrame([
            {"Indikator Kalibrasi": "Multi-class Log Loss (TEST)", "Nilai": f"{cal_m['log_loss']:.4f} (acak ≈ 1.609)"},
            {"Indikator Kalibrasi": "Multi-class Brier Score (TEST)", "Nilai": f"{cal_m['multiclass_brier']:.4f}"},
            {"Indikator Kalibrasi": "Kesepakatan Raw vs Calibrated", "Nilai": f"{agree_pct:.2f}%"},
        ])
        st.markdown(
            '<div class="section-label">Kualitas Probabilitas</div>'
            '<div class="card-title">Evaluasi Platt Scaling (TEST)</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(cal_df, use_container_width=True, hide_index=True)

    st.write("")

    # 5 Evaluation Plot Tabs
    t_cm, t_pc, t_ab, t_roc, t_err = st.tabs([
        "Confusion Matrix",
        "Metrik per Kelas",
        "Ablation & Tuning",
        "Kurva ROC",
        "Analisis Error",
    ])

    with t_cm:
        show_image_if_exists(EVAL_DIR / "confusion_matrix.png", "Confusion Matrix jumlah sampel dan persentase baris (data TEST)")
        mis = eval_data.get("top_misclassifications", [])[:5]
        if mis:
            st.markdown('<div class="section-label" style="margin-top:0.8rem;">5 Pasangan Salah Klasifikasi Terbanyak</div>', unsafe_allow_html=True)
            mis_df = pd.DataFrame([
                {
                    "Label Aktual": m["true_label"],
                    "Prediksi Salah": m["predicted_label"],
                    "Jumlah Sampel": m["count"],
                    "% dari Kelas Aktual": f"{m['pct_of_true_class']:.1f}%",
                }
                for m in mis
            ])
            st.dataframe(mis_df, use_container_width=True, hide_index=True)

    with t_pc:
        show_image_if_exists(EVAL_DIR / "per_class_metrics.png", "Perbandingan Precision, Recall, dan F1-Score tiap kelas (data TEST)")
        pcm = eval_data.get("per_class_metrics", {})
        if pcm:
            pcm_df = pd.DataFrame([
                {
                    "Kelas": k,
                    "Precision": f"{v['precision']:.4f}",
                    "Recall": f"{v['recall']:.4f}",
                    "F1-Score": f"{v['f1_score']:.4f}",
                    "Support": v["support"],
                }
                for k, v in pcm.items()
            ])
            st.dataframe(pcm_df, use_container_width=True, hide_index=True)
        with st.expander("Lihat Classification Report Lengkap (Teks)"):
            st.code(eval_data.get("classification_report_text", ""), language="text")

    with t_ab:
        show_image_if_exists(EVAL_DIR / "ablation_and_tuning.png", "Ablation study fitur vs kernel & perbandingan Train vs CV F1 pada GridSearchCV")
        abl = eval_data.get("ablation_results", [])
        if abl:
            st.markdown('<div class="section-label" style="margin-top:0.7rem;">Tabel Ablation Study (VALID)</div>', unsafe_allow_html=True)
            abl_df = pd.DataFrame([
                {
                    "Mode Fitur": r["mode"],
                    "Dimensi": r["n_features"],
                    "Kernel": r["kernel"],
                    "Accuracy": f"{r['valid_accuracy']:.4f}",
                    "F1-Macro": f"{r['valid_f1_macro']:.4f}",
                    "F1-Weighted": f"{r['valid_f1_weighted']:.4f}",
                }
                for r in abl
            ])
            st.dataframe(abl_df, use_container_width=True, hide_index=True)

        grid_top = eval_data.get("grid_results_top", [])[:5]
        if grid_top:
            st.markdown('<div class="section-label" style="margin-top:0.9rem;">Top 5 Kombinasi GridSearchCV (StratifiedGroupKFold)</div>', unsafe_allow_html=True)
            g_df = pd.DataFrame([
                {
                    "Rank": g["rank"],
                    "Kernel": g["params"].get("svm__kernel", "-"),
                    "C": g["params"].get("svm__C", "-"),
                    "Gamma": str(g["params"].get("svm__gamma", "-")),
                    "Train F1-Macro": f"{g['mean_train_f1_macro']:.4f}",
                    "CV F1-Macro": f"{g['mean_cv_f1_macro']:.4f}",
                    "Std": f"{g['std_cv_f1_macro']:.4f}",
                }
                for g in grid_top
            ])
            st.dataframe(g_df, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="callout-info">'
            '<strong>Temuan Riset Penting untuk Pengembangan Lanjutan:</strong> Pada ablation study '
            'baseline di split VALID, fitur <code>color_only</code> (130 fitur, RBF) mencatat skor '
            'lebih tinggi dibanding gabungan <code>hog_color</code> (3,910 fitur). Hal ini wajar terjadi '
            'karena setelah <code>StandardScaler</code>, 3,780 fitur HOG mendominasi perhitungan jarak '
            'kernel RBF dibandingkan 130 fitur warna. Untuk pengembangan versi berikutnya, pendekatan '
            'seperti <em>PCA</em> pada blok HOG atau pembobotan fitur (<em>FeatureUnion</em>) dapat '
            'mengurangi overfitting sekaligus memperkecil ukuran model.'
            '</div>',
            unsafe_allow_html=True,
        )

    with t_roc:
        show_image_if_exists(EVAL_DIR / "roc_curves.png", "Kurva ROC One-vs-Rest berbasis probabilitas terkalibrasi (data TEST)")
        auc_pc = cal_m.get("roc_auc_per_class", {})
        if auc_pc:
            auc_df = pd.DataFrame([
                {"Kelas": k, "ROC-AUC (OvR)": f"{v:.4f}"}
                for k, v in auc_pc.items()
            ])
            st.dataframe(auc_df, use_container_width=True, hide_index=True)

    with t_err:
        show_image_if_exists(EVAL_DIR / "error_analysis.png", "Contoh sampel TEST yang mengalami salah klasifikasi")
        st.markdown(
            '<div class="callout-warn">'
            '<strong>Pola Kesalahan Dominan:</strong> Mayoritas kesalahan klasifikasi terjadi '
            'antar kelas defisiensi <strong>Boron, Kalium, dan Magnesium (Mg)</strong> karena '
            'rentang profil warna kekuningan (klorosis) ketiga kelas tersebut saling berdekatan. '
            'Sementara itu, kelas <strong>Healthy</strong> dan <strong>Nitrogen</strong> terpisah jauh lebih tegas.'
            '</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 3: EKSPLORASI DATA (EDA)
# ---------------------------------------------------------------------------
def page_eda(meta_df: pd.DataFrame | None):
    render_hero(
        tag="Dataset Roboflow · Palm Oil Leaf Disease Using CV (v1)",
        title="Eksplorasi Data & Preprocessing",
        desc=(
            "Dataset deteksi objek telah dikonversi menjadi potongan daun tunggal (padding 5%) "
            "untuk membuang latar belakang berlebih dan menjamin tidak ada kebocoran data "
            "antar split train, valid, dan test."
        ),
    )

    if meta_df is not None:
        total_samples = len(meta_df)
        unique_sources = int(meta_df["source_image"].nunique()) if "source_image" in meta_df.columns else 0
        n_classes = int(meta_df["label"].nunique())
        train_counts = meta_df[meta_df["split"] == "train"]["label"].value_counts()
        imbalance = float(train_counts.max() / train_counts.min()) if len(train_counts) > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Total Sampel Daun", f"{total_samples:,}", "Hasil crop tunggal (padding 5%)")
        with c2:
            render_kpi_card("Foto Asal Unik", f"{unique_sources:,}", "Zero leakage antar split")
        with c3:
            render_kpi_card("Jumlah Kelas", f"{n_classes}", "Boron, Healthy, Kalium, Mg, N")
        with c4:
            render_kpi_card("Rasio Imbalance (Train)", f"{imbalance:.2f} : 1", "Ditangani class_weight='balanced'")

        st.write("")
        pivot = pd.crosstab(meta_df["label"], meta_df["split"])
        ordered_cols = [c for c in ("train", "valid", "test") if c in pivot.columns]
        pivot = pivot[ordered_cols]
        pivot["Total"] = pivot.sum(axis=1)
        pivot["Persentase (%)"] = (pivot["Total"] / total_samples * 100.0).round(2)
        pivot = pivot.reset_index().rename(columns={"label": "Kelas"})
        st.markdown('<div class="section-label">Distribusi Sampel Aktual</div>', unsafe_allow_html=True)
        st.dataframe(pivot, use_container_width=True, hide_index=True)

    st.write("")
    t1, t2, t3, t4 = st.tabs([
        "Distribusi & Sampel",
        "Ukuran & Orientasi",
        "Profil Warna",
        "Preview Preprocessing & HOG",
    ])

    with t1:
        col_a, col_b = st.columns(2)
        with col_a:
            show_image_if_exists(EDA_DIR / "class_distribution.png", "Distribusi sampel per kelas dan split")
        with col_b:
            show_image_if_exists(EDA_DIR / "sample_images.png", "Contoh visual potongan daun dari tiap kelas")

    with t2:
        show_image_if_exists(EDA_DIR / "crop_dimensions.png", "Distribusi lebar, tinggi, dan rasio aspek (W/H) hasil crop")
        st.markdown(
            '<div class="callout-info">'
            '<strong>Implikasi Desain:</strong> Karena mayoritas potongan daun berbentuk vertikal '
            '(portrait) dan hampir tidak ada yang berbentuk persegi, seluruh citra diselaraskan '
            'dengan <strong>auto-orientasi 90°</strong> lalu diubah ke ukuran <strong>64×128</strong> '
            '(rasio 0.50) agar pola tepi dan gradien HOG tidak terdistorsi.'
            '</div>',
            unsafe_allow_html=True,
        )

    with t3:
        show_image_if_exists(EDA_DIR / "color_profile.png", "Perbandingan profil warna RGB dan HSV antar kelas")

    with t4:
        col_p, col_h = st.columns(2)
        with col_p:
            show_image_if_exists(EDA_DIR / "preprocessing_preview.png", "Transformasi citra asli -> RGB 64×128 -> Grayscale Blur")
        with col_h:
            show_image_if_exists(EDA_DIR / "hog_feature_preview.png", "Visualisasi gradien HOG dan Histogram Hue tiap kelas")


# ---------------------------------------------------------------------------
# PAGE 4: TENTANG SISTEM
# ---------------------------------------------------------------------------
def page_about(predictor: PalmoraPredictor):
    info = predictor.get_model_info()
    render_hero(
        tag="Arsitektur Classical Machine Learning",
        title="Tentang Palmora AI",
        desc=(
            "Palmora AI dirancang khusus menggunakan pendekatan Computer Vision klasik "
            "dan Support Vector Machine (SVM) berbasis Scikit-learn tanpa memanfaatkan "
            "arsitektur Deep Learning (CNN, TensorFlow, PyTorch, atau YOLO)."
        ),
    )

    st.markdown('<div class="section-label">Alur Pipeline Sistem</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="flow-grid">'
        '<div class="flow-step"><div class="flow-num">Tahap 01</div><div class="flow-name">Input Citra</div>'
        '<div class="flow-detail">Membaca file RGB dengan koreksi orientasi EXIF dan validasi ukuran minimum.</div></div>'
        '<div class="flow-step"><div class="flow-num">Tahap 02</div><div class="flow-name">Preprocessing</div>'
        '<div class="flow-detail">Auto-orientasi portrait 90°, resize 64×128, serta blur Gaussian 3×3 untuk HOG.</div></div>'
        '<div class="flow-step"><div class="flow-num">Tahap 03</div><div class="flow-name">Ekstraksi Fitur</div>'
        '<div class="flow-detail">HOG (3,780) + Histogram HSV/RGB (112) + Color Moments (18) = 3,910 fitur.</div></div>'
        '<div class="flow-step"><div class="flow-num">Tahap 04</div><div class="flow-name">Klasifikasi SVM</div>'
        '<div class="flow-detail">StandardScaler + SVC Kernel RBF (C=5.0, class_weight balanced) dalam Pipeline.</div></div>'
        '<div class="flow-step"><div class="flow-num">Tahap 05</div><div class="flow-name">Kalibrasi & Output</div>'
        '<div class="flow-detail">Platt Scaling (sigmoid) pada data valid untuk estimasi probabilitas 5 kelas.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    s_col, l_col = st.columns([1.2, 1.0], gap="large")
    with s_col:
        st.markdown('<div class="section-label">Spesifikasi Artefak Model Aktif</div>', unsafe_allow_html=True)
        bp = info.get("best_params", {})
        splits = info.get("dataset_splits", {})
        spec_df = pd.DataFrame([
            {"Komponen": "Algoritma Utama", "Konfigurasi": f"SVC (Kernel {info['best_kernel'].upper()})"},
            {"Komponen": "Hyperparameter Terbaik", "Konfigurasi": str(bp)},
            {"Komponen": "Mode & Dimensi Fitur", "Konfigurasi": f"{info['feature_mode']} ({info['feature_dim']:,} fitur)"},
            {"Komponen": "Rincian Fitur", "Konfigurasi": f"HOG: {info['hog_dim']:,} | Warna: {info['color_dim']:,}"},
            {"Komponen": "Pembagian Data", "Konfigurasi": f"Train: {splits.get('train', 0):,} | Valid: {splits.get('valid', 0):,} | Test: {splits.get('test_held_out', 0):,}"},
            {"Komponen": "Kalibrasi Probabilitas", "Konfigurasi": info.get("calibration_method", "-")},
            {"Komponen": "Ukuran File Model", "Konfigurasi": f"{info['model_size_mb']} MB ({info['model_path']})"},
            {"Komponen": "Versi Scikit-learn", "Konfigurasi": info.get("sklearn_version", "-")},
            {"Komponen": "Waktu Pelatihan", "Konfigurasi": info.get("created_at", "-")},
        ])
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

    with l_col:
        st.markdown(
            '<div class="palm-card">'
            '<div class="section-label">Batasan & Etika Penggunaan</div>'
            '<div class="card-title">Hal yang Perlu Diperhatikan</div>'
            '<ul class="list-clean">'
            '<li>Model dilatih pada potongan <strong>satu helai daun</strong>, bukan foto satu pohon penuh atau citra drone.</li>'
            '<li>Hasil klasifikasi bersifat <strong>bantuan skrining awal</strong> dan tidak menggantikan uji jaringan daun (LSU) atau rekomendasi resmi agronomis.</li>'
            '<li>Perbedaan pencahayaan ekstrem, daun basah mengilap, atau latar belakang ramai dapat memengaruhi ekstraksi fitur warna dan gradien HOG.</li>'
            '<li>Rekomendasi pemupukan sengaja tidak mencantumkan dosis pasti karena dosis wajib mengacu pada analisis laboratorium tanah/daun.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-label">Ringkasan 5 Kelas Target</div>', unsafe_allow_html=True)
    c_rows = []
    for cname in info["class_names"]:
        ci = CLASS_INFO.get(cname, {})
        c_rows.append({
            "Kode Kelas": cname,
            "Nama Tampilan": ci.get("display_name", cname),
            "Status": ci.get("status", "-"),
            "Catatan Unsur Hara": ci.get("nutrient_note", "-"),
        })
    st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# MAIN APP ENTRYPOINT
# ---------------------------------------------------------------------------
def main():
    try:
        predictor = get_predictor()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()
    except Exception as exc:
        st.error(f"Gagal memuat model SVM: {exc}")
        st.stop()

    eval_data = get_eval_data()
    meta_df = get_metadata_df()
    model_info = predictor.get_model_info()

    with st.sidebar:
        st.markdown(
            '<div class="brand-box">'
            '<div class="brand-eyebrow">Agricultural ML Suite</div>'
            '<h2 class="brand-title">Palmora AI</h2>'
            '<div class="brand-sub">Intelligent Palm Leaf Health Detection</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigasi",
            [
                "Deteksi Daun",
                "Performa Model",
                "Eksplorasi Data (EDA)",
                "Tentang Sistem",
            ],
            label_visibility="collapsed",
        )

        test_acc_text = "-"
        if eval_data:
            test_acc_text = f"{eval_data['raw_svm_test_metrics']['accuracy'] * 100:.2f}%"

        st.markdown(
            f'<div class="sidebar-meta">'
            f'<strong>Status Model:</strong> Aktif<br>'
            f'<strong>Metode:</strong> SVM ({html.escape(model_info["best_kernel"].upper())})<br>'
            f'<strong>Fitur:</strong> {html.escape(model_info["feature_mode"])} ({model_info["feature_dim"]:,})<br>'
            f'<strong>Akurasi TEST:</strong> {test_acc_text}<br>'
            f'<strong>Ukuran Artefak:</strong> {model_info["model_size_mb"]} MB'
            f'</div>',
            unsafe_allow_html=True,
        )

    if page == "Deteksi Daun":
        page_detection(predictor, meta_df)
    elif page == "Performa Model":
        page_performance(eval_data)
    elif page == "Eksplorasi Data (EDA)":
        page_eda(meta_df)
    else:
        page_about(predictor)


if __name__ == "__main__":
    main()