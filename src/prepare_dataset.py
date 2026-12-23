from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import shutil
import yaml
from PIL import Image, UnidentifiedImageError

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Parameter kualitas cropping bounding box
PADDING_RATIO = 0.05     # Tambah ruang 5% di sekitar bbox agar tepi daun utuh
MIN_AREA_RATIO = 0.01    # Buang bbox anomali dengan luas < 1% luas gambar
MIN_SIDE_PX = 16         # Buang potongan gambar terlalu kecil (< 16 piksel)


def load_class_names(raw_dir: Path) -> dict[int, str]:
    yaml_path = raw_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"File data.yaml tidak ditemukan di {raw_dir}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_names = cfg.get("names", [])
    if isinstance(raw_names, list):
        return {i: str(name) for i, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    raise ValueError("Format 'names' di data.yaml tidak dikenali.")


def parse_yolo_line(line: str, class_names: dict[int, str]):
    """
    Membaca satu baris anotasi YOLO:
    - 5 kolom  : bbox standar (class_id xc yc w h)
    - >5 kolom : polygon (class_id x1 y1 x2 y2 ...), dikonversi ke bbox pembungkus
    Mengembalikan tuple: (class_id, xmin_norm, ymin_norm, xmax_norm, ymax_norm, kind)
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    try:
        cid = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if cid not in class_names:
        return None

    if len(parts) == 5:
        xc, yc, w, h = coords
        xmin = xc - w / 2.0
        ymin = yc - h / 2.0
        xmax = xc + w / 2.0
        ymax = yc + h / 2.0
        kind = "bbox"
    else:
        if len(coords) < 6 or len(coords) % 2 != 0:
            return None
        xs = coords[0::2]
        ys = coords[1::2]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        kind = "polygon_to_bbox"

    # Clamp ke rentang [0, 1]
    xmin = max(0.0, min(1.0, xmin))
    ymin = max(0.0, min(1.0, ymin))
    xmax = max(0.0, min(1.0, xmax))
    ymax = max(0.0, min(1.0, ymax))

    return cid, xmin, ymin, xmax, ymax, kind


def scan_leakage(raw_dir: Path, splits: list[str]):
    """
    Mendeteksi gambar identik (MD5) dan foto asal Roboflow (.rf.) yang muncul
    di lebih dari satu split agar tidak terjadi data leakage ke test/valid.
    """
    md5_map = defaultdict(dict)       # md5 -> {split: [img_paths]}
    rf_base_map = defaultdict(set)    # base_name -> {splits}
    file_md5 = {}                     # img_path -> md5

    for split in splits:
        img_dir = raw_dir / split / "images"
        for img_path in sorted(img_dir.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
                continue
            h = hashlib.md5(img_path.read_bytes()).hexdigest()
            file_md5[img_path] = h
            md5_map[h].setdefault(split, []).append(img_path)

            if ".rf." in img_path.name:
                base = img_path.name.split(".rf.")[0]
                rf_base_map[base].add(split)

    # Prioritas perlindungan: TEST paling dijaga, lalu VALID, lalu TRAIN
    skip_paths = set()
    cross_md5_counts = Counter()
    for h, split_dict in md5_map.items():
        if len(split_dict) > 1:
            combo = tuple(sorted(split_dict.keys()))
            cross_md5_counts[combo] += 1
            if "test" in split_dict:
                for sp in ("train", "valid"):
                    skip_paths.update(split_dict.get(sp, []))
            elif "valid" in split_dict:
                skip_paths.update(split_dict.get("train", []))

    cross_rf_counts = Counter(
        tuple(sorted(sps)) for sps in rf_base_map.values() if len(sps) > 1
    )

    return skip_paths, cross_md5_counts, cross_rf_counts


def prepare_dataset():
    print("=" * 65)
    print("KONVERSI DATASET OBJECT DETECTION -> KLASIFIKASI (SVM)")
    print("=" * 65)

    class_names = load_class_names(RAW_DIR)
    splits = [s for s in ["train", "valid", "test"] if (RAW_DIR / s).is_dir()]
    if not splits:
        raise RuntimeError("Folder train/valid/test tidak ditemukan di data/raw/.")

    print("\n1. Memeriksa potensi data leakage lintas split (MD5 & .rf.)...")
    skip_paths, cross_md5, cross_rf = scan_leakage(RAW_DIR, splits)

    print(f"   MD5 persis sama lintas split   : {sum(cross_md5.values())} hash unik")
    for combo, cnt in cross_md5.most_common():
        print(f"     - {combo}: {cnt} gambar")
    print(f"   Nama dasar '.rf.' lintas split : {sum(cross_rf.values())} foto asal unik")
    for combo, cnt in cross_rf.most_common():
        print(f"     - {combo}: {cnt} foto asal")
    print(f"   Gambar dilewati (cegah leakage): {len(skip_paths)}")

    # Bersihkan folder data/processed/ jika sudah ada agar hasil tidak menumpuk
    if PROCESSED_DIR.exists():
        print("\n2. Membersihkan isi lama data/processed/...")
        shutil.rmtree(PROCESSED_DIR)

    for split in splits:
        for cname in class_names.values():
            (PROCESSED_DIR / split / cname).mkdir(parents=True, exist_ok=True)

    print("\n3. Memulai proses cropping bounding box per split...")
    metadata_rows = []
    stats = {
        "class_names": [class_names[i] for i in sorted(class_names.keys())],
        "strategy": "bounding_box_crop_with_5pct_padding",
        "padding_ratio": PADDING_RATIO,
        "min_area_ratio": MIN_AREA_RATIO,
        "min_side_px": MIN_SIDE_PX,
        "leakage_check": {
            "cross_split_exact_md5": sum(cross_md5.values()),
            "cross_split_rf_base": sum(cross_rf.values()),
            "skipped_duplicate_images": len(skip_paths),
        },
        "splits": {},
        "skipped_boxes": Counter(),
        "polygon_converted": 0,
    }

    for split in splits:
        img_dir = RAW_DIR / split / "images"
        lbl_dir = RAW_DIR / split / "labels"
        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

        split_class_counts = Counter()
        split_images_used = 0
        split_crops_saved = 0

        for idx, img_path in enumerate(img_files, start=1):
            if img_path in skip_paths:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            try:
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    img_w, img_h = im_rgb.size

                    with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
                        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

                    img_had_valid_crop = False
                    for box_idx, ln in enumerate(lines):
                        parsed = parse_yolo_line(ln, class_names)
                        if parsed is None:
                            stats["skipped_boxes"]["invalid_format"] += 1
                            continue

                        cid, xmin, ymin, xmax, ymax, kind = parsed
                        if kind == "polygon_to_bbox":
                            stats["polygon_converted"] += 1

                        bw = xmax - xmin
                        bh = ymax - ymin
                        area_ratio = bw * bh

                        if bw <= 0 or bh <= 0 or area_ratio < MIN_AREA_RATIO:
                            stats["skipped_boxes"]["too_small_or_zero_area"] += 1
                            continue

                        # Tambahkan padding tipis agar tepi daun tidak terpotong ketat
                        pad_x = bw * PADDING_RATIO
                        pad_y = bh * PADDING_RATIO

                        x1 = max(0, int(round((xmin - pad_x) * img_w)))
                        y1 = max(0, int(round((ymin - pad_y) * img_h)))
                        x2 = min(img_w, int(round((xmax + pad_x) * img_w)))
                        y2 = min(img_h, int(round((ymax + pad_y) * img_h)))

                        crop_w = x2 - x1
                        crop_h = y2 - y1
                        if crop_w < MIN_SIDE_PX or crop_h < MIN_SIDE_PX:
                            stats["skipped_boxes"]["too_small_pixels"] += 1
                            continue

                        crop_img = im_rgb.crop((x1, y1, x2, y2))
                        cname = class_names[cid]
                        out_name = f"{img_path.stem}_box{box_idx}.jpg"
                        out_path = PROCESSED_DIR / split / cname / out_name
                        crop_img.save(out_path, format="JPEG", quality=95)

                        split_class_counts[cname] += 1
                        split_crops_saved += 1
                        img_had_valid_crop = True

                        metadata_rows.append({
                            "filepath": out_path.as_posix(),
                            "split": split,
                            "label": cname,
                            "class_id": cid,
                            "source_image": img_path.name,
                            "bbox_index": box_idx,
                            "annotation_type": kind,
                            "crop_width": crop_w,
                            "crop_height": crop_h,
                            "bbox_area_ratio": round(area_ratio, 4),
                        })

                    if img_had_valid_crop:
                        split_images_used += 1

            except (UnidentifiedImageError, OSError):
                stats["skipped_boxes"]["corrupt_image"] += 1

            if idx % 1000 == 0 or idx == len(img_files):
                print(f"   [{split.upper()}] Diproses {idx}/{len(img_files)} gambar -> {split_crops_saved} sampel daun tersimpan")

        stats["splits"][split] = {
            "source_images_used": split_images_used,
            "total_crops": split_crops_saved,
            "per_class": {cname: split_class_counts[cname] for cname in stats["class_names"]},
        }

    # Simpan metadata.csv
    metadata_path = PROCESSED_DIR / "metadata.csv"
    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "filepath", "split", "label", "class_id", "source_image",
            "bbox_index", "annotation_type", "crop_width", "crop_height",
            "bbox_area_ratio",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)

    # Simpan dataset_summary.json
    stats["skipped_boxes"] = dict(stats["skipped_boxes"])
    stats["total_samples"] = len(metadata_rows)
    summary_path = PROCESSED_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 65)
    print("RINGKASAN DATASET HASIL KONVERSI (data/processed/)")
    print("=" * 65)
    print(f"  Total sampel daun tersimpan : {stats['total_samples']}")
    print(f"  Anomali bbox dibuang        : {stats['skipped_boxes']}")
    print(f"  Baris polygon dikonversi    : {stats['polygon_converted']}")
    for split in splits:
        sp = stats["splits"][split]
        print(f"\n  Split {split.upper()} (total {sp['total_crops']} sampel dari {sp['source_images_used']} foto):")
        for cname, cnt in sp["per_class"].items():
            print(f"    - {cname:<10}: {cnt:>5} sampel")

    print(f"\n  File metadata tersimpan di  : {metadata_path}")
    print(f"  Ringkasan JSON tersimpan di : {summary_path}")


if __name__ == "__main__":
    prepare_dataset()