from pathlib import Path
import json
import numpy as np
import pandas as pd
import cv2
from PIL import Image, UnidentifiedImageError

import matplotlib
matplotlib.use("Agg")  # Simpan grafik langsung ke file tanpa memblokir terminal
import matplotlib.pyplot as plt
import seaborn as sns

# Konstanta path proyek
METADATA_PATH = Path("data/processed/metadata.csv")
SUMMARY_PATH = Path("data/processed/dataset_summary.json")
OUTPUT_DIR = Path("assets/eda")

# Palet warna konsisten Palmora AI (Agricultural Tech Minimalist)
PALETTE_PRIMARY = "#1B4332"    # Dark forest green
PALETTE_SECONDARY = "#40916C"  # Soft green
PALETTE_ACCENT = "#95D5B2"     # Sage green
PALETTE_TEXT = "#1F2933"       # Dark charcoal
PALETTE_GRID = "#E5E7EB"       # Light gray
CLASS_COLORS = ["#2D6A4F", "#1B4332", "#52B788", "#74C69D", "#40916C"]


def setup_plot_style():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": PALETTE_GRID,
        "axes.linewidth": 0.9,
        "grid.color": PALETTE_GRID,
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "axes.titlecolor": PALETTE_TEXT,
        "axes.labelcolor": PALETTE_TEXT,
        "xtick.color": PALETTE_TEXT,
        "ytick.color": PALETTE_TEXT,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def print_basic_stats(df: pd.DataFrame, class_names: list[str]):
    print("=" * 68)
    print("EXPLORATORY DATA ANALYSIS (EDA) — PALMORA AI")
    print("=" * 68)

    total_samples = len(df)
    print(f"\n1. RINGKASAN UMUM:")
    print(f"   Total sampel daun        : {total_samples}")
    print(f"   Total foto asal unik     : {df['source_image'].nunique()}")
    print(f"   Jumlah kelas             : {len(class_names)} ({', '.join(class_names)})")

    print("\n2. DISTRIBUSI SAMPEL PER KELAS & SPLIT:")
    pivot = pd.crosstab(df["label"], df["split"]).reindex(index=class_names, fill_value=0)
    cols = [c for c in ["train", "valid", "test"] if c in pivot.columns]
    pivot = pivot[cols]
    pivot["Total"] = pivot.sum(axis=1)
    pivot["Persentase (%)"] = (pivot["Total"] / total_samples * 100).round(2)
    print(pivot.to_string())

    # Analisis ketidakseimbangan kelas pada split TRAIN
    train_counts = df[df["split"] == "train"]["label"].value_counts().reindex(class_names, fill_value=0)
    max_cls, max_val = train_counts.idxmax(), int(train_counts.max())
    min_cls, min_val = train_counts.idxmin(), int(train_counts.min())
    imbalance_ratio = max_val / min_val if min_val > 0 else float("inf")

    print(f"\n3. ANALISIS KETIDAKSEIMBANGAN KELAS (TRAIN):")
    print(f"   Kelas terbanyak          : {max_cls} ({max_val} sampel)")
    print(f"   Kelas tersedikit         : {min_cls} ({min_val} sampel)")
    print(f"   Rasio imbalance          : {imbalance_ratio:.2f} : 1")

    # Rata-rata jumlah potongan daun (crop) per foto asal
    print("\n4. RATA-RATA CROP PER FOTO ASAL (TRAIN):")
    train_df = df[df["split"] == "train"]
    for cname in class_names:
        sub = train_df[train_df["label"] == cname]
        n_crops = len(sub)
        n_imgs = sub["source_image"].nunique()
        ratio = n_crops / n_imgs if n_imgs > 0 else 0
        print(f"   - {cname:<10}: {n_crops:>4} crop dari {n_imgs:>4} foto (rata-rata {ratio:.2f} crop/foto)")

    # Analisis ukuran gambar & aspect ratio
    df["aspect_ratio"] = df["crop_width"] / df["crop_height"]
    print("\n5. STATISTIK UKURAN & RASIO ASPEK HASIL CROP (SEMUA SPLIT):")
    print(
        f"   Lebar (px)               : min={df['crop_width'].min()}, "
        f"median={df['crop_width'].median():.0f}, "
        f"mean={df['crop_width'].mean():.1f}, max={df['crop_width'].max()}"
    )
    print(
        f"   Tinggi (px)              : min={df['crop_height'].min()}, "
        f"median={df['crop_height'].median():.0f}, "
        f"mean={df['crop_height'].mean():.1f}, max={df['crop_height'].max()}"
    )
    print(
        f"   Rasio Aspek (W/H)        : min={df['aspect_ratio'].min():.2f}, "
        f"p25={df['aspect_ratio'].quantile(0.25):.2f}, "
        f"median={df['aspect_ratio'].median():.2f}, "
        f"p75={df['aspect_ratio'].quantile(0.75):.2f}, "
        f"max={df['aspect_ratio'].max():.2f}"
    )
    portrait_pct = (df["aspect_ratio"] < 0.8).mean() * 100
    square_pct = ((df["aspect_ratio"] >= 0.8) & (df["aspect_ratio"] <= 1.25)).mean() * 100
    landscape_pct = (df["aspect_ratio"] > 1.25).mean() * 100
    print(
        f"   Orientasi crop           : Portrait (<0.8)={portrait_pct:.1f}% | "
        f"Hampir Persegi (0.8–1.25)={square_pct:.1f}% | "
        f"Landscape (>1.25)={landscape_pct:.1f}%"
    )


def verify_sample_readability(df: pd.DataFrame) -> int:
    corrupt_count = 0
    for fp in df["filepath"]:
        p = Path(fp)
        if not p.exists():
            corrupt_count += 1
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except (UnidentifiedImageError, OSError):
            corrupt_count += 1
    return corrupt_count


def plot_class_distribution(df: pd.DataFrame, class_names: list[str], out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel kiri: Total per kelas
    total_counts = df["label"].value_counts().reindex(class_names, fill_value=0)
    bars = axes[0].bar(class_names, total_counts.values, color=CLASS_COLORS[:len(class_names)], width=0.6)
    axes[0].set_title("Total Sampel Daun per Kelas", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_ylabel("Jumlah Sampel")
    axes[0].set_ylim(0, total_counts.max() * 1.18)
    for bar, val in zip(bars, total_counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, val + total_counts.max() * 0.02,
            f"{val}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9, color=PALETTE_TEXT
        )

    # Panel kanan: Distribusi per split
    split_order = [s for s in ["train", "valid", "test"] if s in df["split"].unique()]
    pivot = pd.crosstab(df["label"], df["split"]).reindex(index=class_names, columns=split_order, fill_value=0)
    x = np.arange(len(class_names))
    width = 0.25
    split_colors = {"train": PALETTE_PRIMARY, "valid": PALETTE_SECONDARY, "test": PALETTE_ACCENT}

    for i, sp in enumerate(split_order):
        offset = (i - (len(split_order) - 1) / 2) * width
        b = axes[1].bar(x + offset, pivot[sp].values, width, label=sp.upper(), color=split_colors[sp])
        for bar, val in zip(b, pivot[sp].values):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, val + pivot.values.max() * 0.015,
                f"{val}", ha="center", va="bottom", fontsize=7.5, color=PALETTE_TEXT
            )

    axes[1].set_title("Distribusi Sampel per Kelas & Split", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names)
    axes[1].set_ylabel("Jumlah Sampel")
    axes[1].set_ylim(0, pivot.values.max() * 1.18)
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sample_images(df: pd.DataFrame, class_names: list[str], out_path: Path, n_samples: int = 4):
    train_df = df[df["split"] == "train"]
    fig, axes = plt.subplots(len(class_names), n_samples, figsize=(10.5, 2.35 * len(class_names)))
    if len(class_names) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cname in enumerate(class_names):
        sub = train_df[train_df["label"] == cname]
        sample_df = sub.sample(n=min(n_samples, len(sub)), random_state=42)

        for col_idx in range(n_samples):
            ax = axes[row_idx, col_idx]
            if col_idx < len(sample_df):
                row = sample_df.iloc[col_idx]
                with Image.open(row["filepath"]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"{row['crop_width']}×{row['crop_height']} px", fontsize=8.5, color="#4B5563")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(PALETTE_GRID)
                spine.set_linewidth(0.8)

            if col_idx == 0:
                ax.set_ylabel(cname, fontsize=11, fontweight="bold", color=PALETTE_PRIMARY, rotation=90, labelpad=10)

    fig.suptitle("Contoh Sampel Daun Hasil Cropping per Kelas (Split Train)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_crop_dimensions(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel kiri: Scatter Lebar vs Tinggi
    sample = df.sample(n=min(2500, len(df)), random_state=42)
    axes[0].scatter(
        sample["crop_width"], sample["crop_height"],
        alpha=0.25, s=16, color=PALETTE_SECONDARY, edgecolors="none"
    )
    axes[0].plot([0, 512], [0, 512], linestyle="--", color=PALETTE_PRIMARY, linewidth=1.2, label="Rasio 1:1 (Persegi)")
    axes[0].set_title("Sebaran Dimensi Hasil Crop (Sampel Acak)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xlabel("Lebar Crop (piksel)")
    axes[0].set_ylabel("Tinggi Crop (piksel)")
    axes[0].set_xlim(0, 520)
    axes[0].set_ylim(0, 520)
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)

    # Panel kanan: Histogram Rasio Aspek (Width / Height)
    median_ar = df["aspect_ratio"].median()
    axes[1].hist(df["aspect_ratio"], bins=40, color=PALETTE_PRIMARY, alpha=0.82, edgecolor="#FFFFFF")
    axes[1].axvline(median_ar, color="#D97706", linestyle="--", linewidth=1.8, label=f"Median W/H = {median_ar:.2f}")
    axes[1].axvline(1.0, color=PALETTE_ACCENT, linestyle=":", linewidth=1.8, label="Persegi (1.00)")
    axes[1].set_title("Distribusi Rasio Aspek (Lebar / Tinggi)", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xlabel("Rasio Aspek (Width / Height)")
    axes[1].set_ylabel("Frekuensi Sampel")
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_and_plot_color_profile(df: pd.DataFrame, class_names: list[str], out_path: Path, max_per_class: int = 200):
    train_df = df[df["split"] == "train"]
    records = []

    print(f"\n6. RATA-RATA PROFIL WARNA (SAMPEL HINGGA {max_per_class} GAMBAR/KELAS DI TRAIN):")
    print(f"   {'Kelas':<10} | {'R':>6} {'G':>6} {'B':>6} | {'H(0-179)':>8} {'S(0-255)':>8} {'V(0-255)':>8}")
    print("   " + "-" * 62)

    for cname in class_names:
        sub = train_df[train_df["label"] == cname]
        sample_df = sub.sample(n=min(max_per_class, len(sub)), random_state=42)

        rgb_means = []
        hsv_means = []
        for fp in sample_df["filepath"]:
            img_bgr = cv2.imread(str(fp))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            rgb_means.append(img_rgb.mean(axis=(0, 1)))
            hsv_means.append(img_hsv.mean(axis=(0, 1)))

        avg_rgb = np.mean(rgb_means, axis=0)
        avg_hsv = np.mean(hsv_means, axis=0)
        print(
            f"   {cname:<10} | {avg_rgb[0]:>6.1f} {avg_rgb[1]:>6.1f} {avg_rgb[2]:>6.1f} | "
            f"{avg_hsv[0]:>8.1f} {avg_hsv[1]:>8.1f} {avg_hsv[2]:>8.1f}"
        )
        records.append({
            "label": cname,
            "R": avg_rgb[0], "G": avg_rgb[1], "B": avg_rgb[2],
            "H": avg_hsv[0], "S": avg_hsv[1], "V": avg_hsv[2],
        })

    color_df = pd.DataFrame(records)
    x = np.arange(len(class_names))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Grafik RGB
    axes[0].bar(x - w, color_df["R"], width=w, label="Red (R)", color="#C8553D")
    axes[0].bar(x,     color_df["G"], width=w, label="Green (G)", color="#2D6A4F")
    axes[0].bar(x + w, color_df["B"], width=w, label="Blue (B)", color="#4A7C9B")
    axes[0].set_title("Rata-rata Intensitas RGB per Kelas", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names)
    axes[0].set_ylabel("Nilai Piksel (0–255)")
    axes[0].set_ylim(0, 255)
    axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)

    # Grafik HSV
    axes[1].bar(x - w, color_df["H"], width=w, label="Hue (0–179)", color="#D97706")
    axes[1].bar(x,     color_df["S"], width=w, label="Saturation (0–255)", color="#40916C")
    axes[1].bar(x + w, color_df["V"], width=w, label="Value (0–255)", color="#1B4332")
    axes[1].set_title("Rata-rata Komponen HSV per Kelas", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names)
    axes[1].set_ylabel("Nilai Kanal HSV")
    axes[1].set_ylim(0, 255)
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    if not METADATA_PATH.exists() or not SUMMARY_PATH.exists():
        print("[ERROR] File metadata.csv atau dataset_summary.json tidak ditemukan.")
        print("Jalankan dulu: python src/prepare_dataset.py")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    class_names = summary["class_names"]
    df = pd.read_csv(METADATA_PATH)

    print_basic_stats(df, class_names)

    print("\n   Memverifikasi seluruh file gambar di data/processed/...")
    corrupt_count = verify_sample_readability(df)
    print(f"   File hilang / rusak      : {corrupt_count}")

    plot_class_distribution(df, class_names, OUTPUT_DIR / "class_distribution.png")
    plot_sample_images(df, class_names, OUTPUT_DIR / "sample_images.png")
    plot_crop_dimensions(df, OUTPUT_DIR / "crop_dimensions.png")
    analyze_and_plot_color_profile(df, class_names, OUTPUT_DIR / "color_profile.png")

    print("\n" + "=" * 68)
    print("VISUALISASI EDA BERHASIL DISIMPAN")
    print("=" * 68)
    for png in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {png.as_posix()}")


if __name__ == "__main__":
    main()