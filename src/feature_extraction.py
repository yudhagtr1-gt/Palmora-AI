from pathlib import Path
import time
import numpy as np
import cv2
from skimage.feature import hog
from skimage import exposure

# Mendukung eksekusi langsung (python src/feature_extraction.py)
# maupun impor modul (from src.feature_extraction import ...)
try:
    from src.preprocessing import preprocess_image, get_preprocessing_config
except ImportError:
    from preprocessing import preprocess_image, get_preprocessing_config


# Konfigurasi default ekstraksi fitur (standar Dalal-Triggs untuk citra 64x128)
DEFAULT_HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
}

DEFAULT_COLOR_PARAMS = {
    "hsv_bins": (32, 16, 16),   # Hue lebih rapat (32 bin) untuk bedakan hijau vs kuning
    "rgb_bins": (16, 16, 16),
    "include_moments": True,    # Mean, Std, dan Skewness pada RGB & HSV
}

VALID_MODES = ("hog_only", "color_only", "hog_color")


def get_feature_config(
    mode: str = "hog_color",
    hog_params: dict | None = None,
    color_params: dict | None = None,
) -> dict:
    """Mengembalikan konfigurasi fitur agar tersimpan konsisten bersama model SVM."""
    if mode not in VALID_MODES:
        raise ValueError(f"Mode fitur tidak valid: '{mode}'. Pilih salah satu: {VALID_MODES}")

    return {
        "mode": mode,
        "hog_params": dict(hog_params or DEFAULT_HOG_PARAMS),
        "color_params": dict(color_params or DEFAULT_COLOR_PARAMS),
    }


def extract_hog_features(
    gray_hog: np.ndarray,
    hog_params: dict | None = None,
    visualize: bool = False,
):
    """
    Mengekstrak fitur Histogram of Oriented Gradients (HOG) dari citra grayscale [0, 1].
    Pada citra 64x128 (array 128x64), konfigurasi default menghasilkan 3.780 fitur.
    """
    params = hog_params or DEFAULT_HOG_PARAMS
    safe_gray = np.clip(gray_hog.astype(np.float32), 0.0, 1.0)

    result = hog(
        safe_gray,
        orientations=int(params["orientations"]),
        pixels_per_cell=tuple(params["pixels_per_cell"]),
        cells_per_block=tuple(params["cells_per_block"]),
        block_norm=str(params["block_norm"]),
        transform_sqrt=bool(params.get("transform_sqrt", True)),
        visualize=visualize,
        feature_vector=True,
    )

    if visualize:
        features, hog_image = result
        return np.asarray(features, dtype=np.float32), hog_image
    return np.asarray(result, dtype=np.float32)


def _normalized_hist(channel: np.ndarray, bins: int, upper_bound: int) -> np.ndarray:
    """Menghitung histogram 1 kanal dan menormalisasinya agar jumlah total = 1.0."""
    hist = cv2.calcHist([channel], [0], None, [int(bins)], [0, int(upper_bound)]).flatten()
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def extract_color_histogram(
    rgb_uint8: np.ndarray,
    hsv_bins: tuple[int, int, int] = (32, 16, 16),
    rgb_bins: tuple[int, int, int] = (16, 16, 16),
) -> np.ndarray:
    """
    Mengekstrak histogram warna ternormalisasi dari ruang warna HSV dan RGB.
    Total default: (32 + 16 + 16) + (16 + 16 + 16) = 112 fitur.
    """
    img_hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)

    # Rentang OpenCV uint8: H [0, 180), S & V [0, 256), R/G/B [0, 256)
    h_hist = _normalized_hist(img_hsv[:, :, 0], hsv_bins[0], 180)
    s_hist = _normalized_hist(img_hsv[:, :, 1], hsv_bins[1], 256)
    v_hist = _normalized_hist(img_hsv[:, :, 2], hsv_bins[2], 256)

    r_hist = _normalized_hist(rgb_uint8[:, :, 0], rgb_bins[0], 256)
    g_hist = _normalized_hist(rgb_uint8[:, :, 1], rgb_bins[1], 256)
    b_hist = _normalized_hist(rgb_uint8[:, :, 2], rgb_bins[2], 256)

    return np.concatenate([h_hist, s_hist, v_hist, r_hist, g_hist, b_hist]).astype(np.float32)


def _channel_moments(channel_norm: np.ndarray) -> list[float]:
    """Menghitung mean, std, dan skewness dengan proteksi untuk citra homogen."""
    flat = channel_norm.astype(np.float64).ravel()
    mean = float(flat.mean())
    std = float(flat.std())
    if std < 1e-7:
        skew = 0.0
    else:
        skew = float(np.mean(((flat - mean) / std) ** 3))
    return [mean, std, skew]


def extract_color_moments(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Mengekstrak 3 momen statistik (mean, std, skewness) untuk tiap kanal RGB & HSV
    yang telah dinormalisasi ke rentang [0, 1]. Total: 6 kanal x 3 = 18 fitur.
    """
    rgb_f = rgb_uint8.astype(np.float32) / 255.0
    hsv_u8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv_f = np.empty_like(hsv_u8)
    hsv_f[:, :, 0] = hsv_u8[:, :, 0] / 180.0
    hsv_f[:, :, 1] = hsv_u8[:, :, 1] / 255.0
    hsv_f[:, :, 2] = hsv_u8[:, :, 2] / 255.0

    moments = []
    for ch in range(3):
        moments.extend(_channel_moments(rgb_f[:, :, ch]))
    for ch in range(3):
        moments.extend(_channel_moments(hsv_f[:, :, ch]))

    return np.asarray(moments, dtype=np.float32)


def extract_color_features(
    rgb_uint8: np.ndarray,
    color_params: dict | None = None,
) -> np.ndarray:
    """Menggabungkan histogram warna (HSV + RGB) dan opsional momen warna."""
    params = color_params or DEFAULT_COLOR_PARAMS
    hist = extract_color_histogram(
        rgb_uint8,
        hsv_bins=tuple(params["hsv_bins"]),
        rgb_bins=tuple(params["rgb_bins"]),
    )
    if params.get("include_moments", True):
        moments = extract_color_moments(rgb_uint8)
        return np.concatenate([hist, moments]).astype(np.float32)
    return hist


def extract_features_from_preprocessed(
    preprocessed: dict,
    mode: str = "hog_color",
    hog_params: dict | None = None,
    color_params: dict | None = None,
    return_hog_image: bool = False,
):
    """
    Mengekstrak vektor fitur dari dictionary hasil preprocess_image().
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Mode fitur tidak valid: '{mode}'. Pilih salah satu: {VALID_MODES}")

    parts = []
    hog_image = None

    if mode in ("hog_only", "hog_color"):
        if return_hog_image:
            hog_vec, hog_image = extract_hog_features(
                preprocessed["gray_hog"], hog_params=hog_params, visualize=True
            )
        else:
            hog_vec = extract_hog_features(
                preprocessed["gray_hog"], hog_params=hog_params, visualize=False
            )
        parts.append(hog_vec)

    if mode in ("color_only", "hog_color"):
        color_vec = extract_color_features(
            preprocessed["rgb_uint8"], color_params=color_params
        )
        parts.append(color_vec)

    features = np.concatenate(parts).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    if return_hog_image:
        return features, hog_image
    return features


def extract_features(
    image_input,
    mode: str = "hog_color",
    preprocessing_config: dict | None = None,
    hog_params: dict | None = None,
    color_params: dict | None = None,
    return_details: bool = False,
):
    """
    Fungsi end-to-end (preprocessing + ekstraksi fitur) untuk 1 citra.
    Dipakai bersama oleh pipeline evaluasi dan aplikasi Streamlit.
    """
    pp_cfg = preprocessing_config or get_preprocessing_config()
    preprocessed = preprocess_image(
        image_input,
        target_size=tuple(pp_cfg["target_size"]),
        auto_orient=bool(pp_cfg["auto_orient_portrait"]),
        blur_ksize=tuple(pp_cfg["gaussian_blur_ksize"]),
    )

    if return_details:
        want_hog_img = mode in ("hog_only", "hog_color")
        features, hog_image = extract_features_from_preprocessed(
            preprocessed,
            mode=mode,
            hog_params=hog_params,
            color_params=color_params,
            return_hog_image=want_hog_img,
        )
        return {
            "features": features,
            "preprocessed": preprocessed,
            "hog_image": hog_image,
            "feature_dim": int(features.shape[0]),
        }

    return extract_features_from_preprocessed(
        preprocessed,
        mode=mode,
        hog_params=hog_params,
        color_params=color_params,
        return_hog_image=False,
    )


def extract_dataset_features(
    filepaths: list[str | Path],
    mode: str = "hog_color",
    preprocessing_config: dict | None = None,
    hog_params: dict | None = None,
    color_params: dict | None = None,
    verbose_every: int = 1000,
) -> tuple[np.ndarray, list[int]]:
    """
    Mengekstrak fitur untuk sekumpulan path gambar secara batch.
    Mengembalikan (matriks X float32, daftar index gagal jika ada).
    """
    feature_list = []
    failed_indices = []
    total = len(filepaths)
    t0 = time.perf_counter()

    for idx, fp in enumerate(filepaths):
        try:
            vec = extract_features(
                fp,
                mode=mode,
                preprocessing_config=preprocessing_config,
                hog_params=hog_params,
                color_params=color_params,
                return_details=False,
            )
            feature_list.append(vec)
        except Exception as exc:
            print(f"  [PERINGATAN] Gagal memproses {fp}: {exc}")
            failed_indices.append(idx)

        if verbose_every and ((idx + 1) % verbose_every == 0 or (idx + 1) == total):
            elapsed = time.perf_counter() - t0
            print(f"  Ekstraksi [{mode}]: {idx + 1}/{total} gambar ({elapsed:.1f} detik)")

    if not feature_list:
        raise RuntimeError("Tidak ada fitur yang berhasil diekstrak.")

    return np.vstack(feature_list).astype(np.float32), failed_indices


def get_feature_dimensions(
    hog_params: dict | None = None,
    color_params: dict | None = None,
    target_size: tuple[int, int] = (64, 128),
) -> dict:
    """Menghitung rincian dimensi masing-masing kelompok fitur."""
    w, h = target_size
    dummy_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    dummy_gray = np.zeros((h, w), dtype=np.float32)

    hog_dim = int(extract_hog_features(dummy_gray, hog_params=hog_params).shape[0])
    c_params = color_params or DEFAULT_COLOR_PARAMS
    hist_dim = int(
        extract_color_histogram(
            dummy_rgb,
            hsv_bins=tuple(c_params["hsv_bins"]),
            rgb_bins=tuple(c_params["rgb_bins"]),
        ).shape[0]
    )
    mom_dim = int(extract_color_moments(dummy_rgb).shape[0]) if c_params.get("include_moments", True) else 0

    return {
        "hog_only": hog_dim,
        "color_hist": hist_dim,
        "color_moments": mom_dim,
        "color_only": hist_dim + mom_dim,
        "hog_color": hog_dim + hist_dim + mom_dim,
    }


def _run_self_test():
    """Pengujian fungsional, konsistensi, kecepatan, dan visualisasi HOG + HSV."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metadata_path = Path("data/processed/metadata.csv")
    output_path = Path("assets/eda/hog_feature_preview.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("PENGUJIAN MODUL EKSTRAKSI FITUR (HOG + WARNA) — PALMORA AI")
    print("=" * 68)

    pp_cfg = get_preprocessing_config()
    dims = get_feature_dimensions(target_size=tuple(pp_cfg["target_size"]))
    print("\n1. RINCIAN DIMENSI FITUR (citra 64x128):")
    print(f"   - HOG (orient=9, cell=8x8, block=2x2) : {dims['hog_only']:>5} fitur")
    print(f"   - Histogram Warna (HSV + RGB)         : {dims['color_hist']:>5} fitur")
    print(f"   - Color Moments (RGB + HSV)           : {dims['color_moments']:>5} fitur")
    print(f"   - Total mode 'color_only'             : {dims['color_only']:>5} fitur")
    print(f"   - Total mode 'hog_color' (gabungan)   : {dims['hog_color']:>5} fitur")

    # Uji proteksi citra homogen (tanpa pembagian nol / NaN)
    blank = np.full((128, 64, 3), 128, dtype=np.uint8)
    blank_vec = extract_features(blank, mode="hog_color")
    assert np.all(np.isfinite(blank_vec)), "Ditemukan NaN/Inf pada citra homogen!"
    print("\n2. UJI CITRA HOMOGEN (CEK NaN/Inf)       : BERHASIL (0 NaN / 0 Inf)")

    if not metadata_path.exists():
        print(f"\n[ERROR] {metadata_path} tidak ditemukan.")
        return

    df = pd.read_csv(metadata_path)
    train_df = df[df["split"] == "train"]
    class_names = sorted(train_df["label"].unique())

    print("\n3. UJI EKSTRAKSI PADA 1 SAMPEL PER KELAS (TRAIN):")
    fig, axes = plt.subplots(len(class_names), 4, figsize=(11.5, 2.75 * len(class_names)))
    if len(class_names) == 1:
        axes = np.expand_dims(axes, axis=0)

    times_ms = []
    first_fp = None
    first_vec = None

    for idx, cname in enumerate(class_names):
        row = train_df[train_df["label"] == cname].sample(n=1, random_state=42).iloc[0]
        fp = row["filepath"]

        t_start = time.perf_counter()
        details = extract_features(fp, mode="hog_color", return_details=True)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        times_ms.append(elapsed_ms)

        vec = details["features"]
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))

        if first_fp is None:
            first_fp = fp
            first_vec = vec

        print(
            f"   [{cname:<8}] dim={vec.shape[0]} | dtype={vec.dtype} | "
            f"min={vec.min():.3f}, max={vec.max():.3f} | waktu={elapsed_ms:.1f} ms"
        )

        # Kolom 1: Citra RGB setelah preprocessing
        axes[idx, 0].imshow(details["preprocessed"]["rgb_uint8"])
        axes[idx, 0].set_title("RGB 64×128", fontsize=9)
        axes[idx, 0].set_ylabel(cname, fontsize=10.5, fontweight="bold", color="#1B4332")
        axes[idx, 0].set_xticks([])
        axes[idx, 0].set_yticks([])

        # Kolom 2: Grayscale Blur
        axes[idx, 1].imshow(details["preprocessed"]["gray_hog"], cmap="gray")
        axes[idx, 1].set_title("Grayscale Blur", fontsize=9)
        axes[idx, 1].set_xticks([])
        axes[idx, 1].set_yticks([])

        # Kolom 3: Visualisasi HOG
        hog_vis = exposure.rescale_intensity(details["hog_image"], in_range=(0, details["hog_image"].max() or 1))
        axes[idx, 2].imshow(hog_vis, cmap="viridis")
        axes[idx, 2].set_title("Visualisasi Gradien HOG", fontsize=9)
        axes[idx, 2].set_xticks([])
        axes[idx, 2].set_yticks([])

        # Kolom 4: Histogram Hue (32 bin pertama dari blok fitur warna)
        hue_hist = vec[dims["hog_only"] : dims["hog_only"] + DEFAULT_COLOR_PARAMS["hsv_bins"][0]]
        bins_x = np.arange(len(hue_hist))
        axes[idx, 3].bar(bins_x, hue_hist, color="#2D6A4F", width=0.85)
        axes[idx, 3].set_title("Histogram Hue (32 Bin)", fontsize=9)
        axes[idx, 3].set_xlim(-0.5, len(hue_hist) - 0.5)
        axes[idx, 3].set_ylim(0, max(0.35, float(hue_hist.max()) * 1.15))
        axes[idx, 3].tick_params(labelsize=7.5)

    # Uji konsistensi deterministik (pemanggilan ulang harus identik)
    vec_repeat = extract_features(first_fp, mode="hog_color")
    assert np.allclose(first_vec, vec_repeat), "Hasil ekstraksi tidak deterministik!"
    print("\n4. UJI KONSISTENSI DETERMINISTIK         : BERHASIL (vektor identik)")

    avg_ms = float(np.mean(times_ms))
    est_all_sec = (avg_ms * len(df)) / 1000.0
    print(f"5. KECEPATAN RATA-RATA                   : {avg_ms:.1f} ms/gambar")
    print(f"   Estimasi ekstraksi {len(df)} gambar        : ±{est_all_sec:.1f} detik")

    fig.suptitle("Visualisasi Ekstraksi Fitur HOG & Histogram Hue — Palmora AI", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nPreview visual disimpan di: {output_path.as_posix()}")


if __name__ == "__main__":
    _run_self_test()