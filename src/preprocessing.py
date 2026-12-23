from pathlib import Path
import io
import numpy as np
import cv2
from PIL import Image, ImageOps, UnidentifiedImageError

# Konstanta preprocessing terpusat (dipakai oleh training, evaluasi, dan Streamlit)
TARGET_SIZE = (64, 128)         # Format (width, height), rasio 0.50 sesuai EDA
AUTO_ORIENT_PORTRAIT = True     # Putar 90° gambar landscape agar searah portrait
GAUSSIAN_BLUR_KSIZE = (3, 3)    # Blur halus khusus grayscale untuk meredam noise HOG
MIN_INPUT_SIDE = 10             # Batas minimum piksel agar input tidak terlalu kecil


def get_preprocessing_config() -> dict:
    """Mengembalikan konfigurasi preprocessing untuk disimpan bersama model SVM."""
    return {
        "target_size": TARGET_SIZE,
        "auto_orient_portrait": AUTO_ORIENT_PORTRAIT,
        "gaussian_blur_ksize": GAUSSIAN_BLUR_KSIZE,
        "min_input_side": MIN_INPUT_SIDE,
    }


def load_image_rgb(image_input) -> np.ndarray:
    """
    Membaca gambar dari berbagai sumber (Path, str, bytes, UploadedFile Streamlit,
    PIL Image, atau numpy array) dan mengembalikannya sebagai array RGB uint8.
    """
    try:
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                raise FileNotFoundError(f"File gambar tidak ditemukan: {path}")
            with Image.open(path) as im:
                im_fixed = ImageOps.exif_transpose(im).convert("RGB")
                img_rgb = np.array(im_fixed, dtype=np.uint8)

        elif isinstance(image_input, bytes):
            if len(image_input) == 0:
                raise ValueError("Data gambar kosong (0 byte).")
            with Image.open(io.BytesIO(image_input)) as im:
                im_fixed = ImageOps.exif_transpose(im).convert("RGB")
                img_rgb = np.array(im_fixed, dtype=np.uint8)

        elif isinstance(image_input, Image.Image):
            im_fixed = ImageOps.exif_transpose(image_input).convert("RGB")
            img_rgb = np.array(im_fixed, dtype=np.uint8)

        elif isinstance(image_input, np.ndarray):
            arr = image_input
            if arr.ndim == 2:
                img_rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                img_rgb = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
            elif arr.ndim == 3 and arr.shape[2] == 3:
                img_rgb = arr.copy()
            else:
                raise ValueError(f"Dimensi array gambar tidak valid: {arr.shape}")

            if img_rgb.dtype != np.uint8:
                if img_rgb.max() <= 1.0:
                    img_rgb = (np.clip(img_rgb, 0.0, 1.0) * 255).astype(np.uint8)
                else:
                    img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

        elif hasattr(image_input, "read"):
            raw_bytes = image_input.read()
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            return load_image_rgb(raw_bytes)

        else:
            raise TypeError(f"Tipe input gambar tidak didukung: {type(image_input)}")

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "File tidak valid atau bukan gambar yang dapat dibaca."
        ) from exc

    h, w = img_rgb.shape[:2]
    if h < MIN_INPUT_SIDE or w < MIN_INPUT_SIDE:
        raise ValueError(
            f"Ukuran gambar terlalu kecil ({w}x{h} px). Minimal {MIN_INPUT_SIDE}x{MIN_INPUT_SIDE} px."
        )

    return img_rgb


def orient_to_portrait(img_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Memutar gambar landscape (lebar > tinggi) sebesar 90° searah jarum jam
    agar seluruh sampel daun memiliki orientasi vertikal yang seragam.
    """
    h, w = img_rgb.shape[:2]
    if w > h:
        return cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE), True
    return img_rgb, False


def resize_image(
    img_rgb: np.ndarray,
    target_size: tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """
    Mengubah ukuran gambar ke target_size = (width, height) dengan metode
    interpolasi adaptif agar ketajaman tepi dan tekstur daun tetap terjaga.
    """
    src_h, src_w = img_rgb.shape[:2]
    dst_w, dst_h = target_size

    # INTER_AREA optimal saat memperkecil gambar; INTER_CUBIC saat memperbesar
    if dst_w < src_w or dst_h < src_h:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_CUBIC

    return cv2.resize(img_rgb, (dst_w, dst_h), interpolation=interpolation)


def prepare_gray_for_hog(
    img_rgb_uint8: np.ndarray,
    blur_ksize: tuple[int, int] = GAUSSIAN_BLUR_KSIZE,
) -> np.ndarray:
    """
    Menyiapkan citra grayscale float32 [0.0, 1.0] dengan blur Gaussian halus
    untuk mengurangi noise acak sebelum dihitung gradien HOG.
    """
    gray = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2GRAY)
    if blur_ksize is not None and blur_ksize[0] >= 3 and blur_ksize[1] >= 3:
        gray = cv2.GaussianBlur(gray, blur_ksize, 0)
    return gray.astype(np.float32) / 255.0


def preprocess_image(
    image_input,
    target_size: tuple[int, int] = TARGET_SIZE,
    auto_orient: bool = AUTO_ORIENT_PORTRAIT,
    blur_ksize: tuple[int, int] = GAUSSIAN_BLUR_KSIZE,
) -> dict:
    """
    Pipeline preprocessing lengkap untuk satu citra daun kelapa sawit.

    Mengembalikan dictionary:
      - original_rgb  : RGB uint8 asli sebelum orientasi/resize
      - rgb_uint8     : RGB uint8 hasil orientasi & resize (untuk histogram warna)
      - rgb_norm      : RGB float32 [0.0, 1.0] hasil normalisasi
      - gray_hog      : Grayscale float32 [0.0, 1.0] ter-blur halus (untuk HOG)
      - original_size : tuple (width, height) asli
      - final_size    : tuple (width, height) akhir
      - was_rotated   : bool apakah gambar diputar 90° ke portrait
    """
    original_rgb = load_image_rgb(image_input)
    orig_h, orig_w = original_rgb.shape[:2]

    if auto_orient:
        oriented_rgb, was_rotated = orient_to_portrait(original_rgb)
    else:
        oriented_rgb, was_rotated = original_rgb, False

    rgb_uint8 = resize_image(oriented_rgb, target_size=target_size)
    rgb_norm = rgb_uint8.astype(np.float32) / 255.0
    gray_hog = prepare_gray_for_hog(rgb_uint8, blur_ksize=blur_ksize)

    return {
        "original_rgb": original_rgb,
        "rgb_uint8": rgb_uint8,
        "rgb_norm": rgb_norm,
        "gray_hog": gray_hog,
        "original_size": (orig_w, orig_h),
        "final_size": (rgb_uint8.shape[1], rgb_uint8.shape[0]),
        "was_rotated": was_rotated,
    }


def _run_self_test():
    """Pengujian singkat modul preprocessing & pembuatan gambar perbandingan."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metadata_path = Path("data/processed/metadata.csv")
    output_path = Path("assets/eda/preprocessing_preview.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PENGUJIAN MODUL PREPROCESSING — PALMORA AI")
    print("=" * 65)
    print(f"Konfigurasi aktif: {get_preprocessing_config()}")

    if not metadata_path.exists():
        print(f"[ERROR] {metadata_path} tidak ditemukan.")
        return

    df = pd.read_csv(metadata_path)
    train_df = df[df["split"] == "train"].copy()

    # Ambil 1 contoh landscape (untuk melihat auto-orientasi) + 3 contoh kelas berbeda
    samples = []
    landscape_df = train_df[train_df["crop_width"] > train_df["crop_height"]]
    if len(landscape_df) > 0:
        samples.append(landscape_df.sample(n=1, random_state=42).iloc[0])

    used_labels = {s["label"] for s in samples}
    for cname in sorted(train_df["label"].unique()):
        if len(samples) >= 4:
            break
        if cname in used_labels:
            continue
        sub = train_df[(train_df["label"] == cname) & (train_df["crop_height"] >= train_df["crop_width"])]
        if len(sub) > 0:
            samples.append(sub.sample(n=1, random_state=42).iloc[0])
            used_labels.add(cname)

    fig, axes = plt.subplots(len(samples), 3, figsize=(9.5, 2.9 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    print("\nHasil uji pada 4 sampel train:")
    for idx, row in enumerate(samples):
        res = preprocess_image(row["filepath"])
        print(
            f"  [{row['label']:<8}] Asli: {res['original_size'][0]}x{res['original_size'][1]} -> "
            f"Akhir: {res['final_size'][0]}x{res['final_size'][1]} | "
            f"Rotasi 90°: {res['was_rotated']} | "
            f"rgb_norm: [{res['rgb_norm'].min():.2f}, {res['rgb_norm'].max():.2f}] | "
            f"gray_hog: [{res['gray_hog'].min():.2f}, {res['gray_hog'].max():.2f}]"
        )

        # Kolom 1: Asli
        axes[idx, 0].imshow(res["original_rgb"])
        orient_note = " (Landscape)" if res["was_rotated"] else " (Portrait)"
        axes[idx, 0].set_title(
            f"Asli: {res['original_size'][0]}×{res['original_size'][1]}{orient_note}",
            fontsize=9.5,
        )
        axes[idx, 0].set_ylabel(row["label"], fontsize=10.5, fontweight="bold", color="#1B4332")

        # Kolom 2: RGB hasil orientasi & resize
        axes[idx, 1].imshow(res["rgb_uint8"])
        rot_text = " (diputar 90°)" if res["was_rotated"] else ""
        axes[idx, 1].set_title(
            f"RGB Resize {res['final_size'][0]}×{res['final_size'][1]}{rot_text}",
            fontsize=9.5,
        )

        # Kolom 3: Grayscale halus untuk HOG
        axes[idx, 2].imshow(res["gray_hog"], cmap="gray")
        axes[idx, 2].set_title("Grayscale Blur (Input HOG)", fontsize=9.5)

        for col in range(3):
            axes[idx, col].set_xticks([])
            axes[idx, col].set_yticks([])

    fig.suptitle("Perbandingan Sebelum & Sesudah Preprocessing — Palmora AI", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Uji validasi error pada file non-gambar
    try:
        preprocess_image(b"bukan file gambar")
        print("\n[PERINGATAN] Validasi byte invalid seharusnya gagal!")
    except ValueError as err:
        print(f"\nUji penolakan input invalid BERHASIL: '{err}'")

    print(f"Preview visual disimpan di: {output_path.as_posix()}")


if __name__ == "__main__":
    _run_self_test()