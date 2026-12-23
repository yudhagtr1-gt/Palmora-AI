from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import statistics
import yaml
from PIL import Image, UnidentifiedImageError

RAW_DIR = Path("data/raw")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_data_yaml(raw_dir: Path):
    yaml_path = raw_dir / "data.yaml"
    if not yaml_path.exists():
        found = list(raw_dir.rglob("data.yaml"))
        print("[PERINGATAN] data.yaml tidak ditemukan langsung di data/raw/.")
        if found:
            print("File data.yaml ditemukan di subfolder berikut:")
            for p in found:
                print(f"  - {p}")
            print("Pindahkan isi folder tersebut langsung ke data/raw/ lalu jalankan ulang.")
        else:
            print("Tidak ada file data.yaml di dalam data/raw/.")
        return None, {}

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_names = cfg.get("names", [])
    if isinstance(raw_names, list):
        class_names = {i: str(name) for i, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        class_names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        class_names = {}

    return cfg, class_names


def inspect_readme(raw_dir: Path):
    for filename in ["README.roboflow.txt", "README.dataset.txt"]:
        path = raw_dir / filename
        if path.exists():
            print(f"\n--- Isi Singkat {filename} ---")
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [line.rstrip() for line in f.readlines()]
            for line in lines[:25]:
                if line.strip():
                    print(f"  {line}")


def inspect_dataset():
    print("=" * 65)
    print("INSPEKSI DATASET MENTAH — PALMORA AI")
    print("=" * 65)

    if not RAW_DIR.exists():
        print(f"[ERROR] Folder tidak ditemukan: {RAW_DIR.resolve()}")
        return

    print("\n1. STRUKTUR TOP-LEVEL data/raw/:")
    for item in sorted(RAW_DIR.iterdir()):
        jenis = "[DIR] " if item.is_dir() else "[FILE]"
        print(f"  {jenis} {item.name}")

    cfg, class_names = load_data_yaml(RAW_DIR)
    if cfg is None:
        return

    print("\n2. INFORMASI data.yaml:")
    print(f"  nc (jumlah kelas) : {cfg.get('nc', len(class_names))}")
    print(f"  path train        : {cfg.get('train')}")
    print(f"  path val          : {cfg.get('val')}")
    print(f"  path test         : {cfg.get('test')}")
    print("  Daftar kelas asli :")
    for cid in sorted(class_names.keys()):
        print(f"    [{cid}] {class_names[cid]}")

    inspect_readme(RAW_DIR)

    # Cek folder split yang tersedia
    candidate_splits = ["train", "valid", "val", "test"]
    splits = [s for s in candidate_splits if (RAW_DIR / s).is_dir()]
    if not splits:
        print("\n[ERROR] Folder train/valid/test tidak ditemukan di data/raw/.")
        return

    print(f"\n3. PEMERIKSAAN SETIAP SPLIT ({', '.join(splits)})...")
    print("   (Proses membaca & validasi gambar mungkin butuh beberapa detik)")

    hash_to_splits = defaultdict(set)
    rf_base_to_splits = defaultdict(set)
    total_bbox_per_class = Counter()
    total_single_class_imgs = Counter()
    total_summary = Counter()
    sample_label_shown = 0

    for split in splits:
        split_dir = RAW_DIR / split
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"

        print(f"\n--- Split: {split.upper()} ---")
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            print(f"  [PERINGATAN] Subfolder images/ atau labels/ tidak lengkap di {split_dir}")
            continue

        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        lbl_files = sorted(
            p for p in lbl_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        )

        img_by_stem = {p.stem: p for p in img_files}
        lbl_by_stem = {p.stem: p for p in lbl_files}

        imgs_without_lbl = set(img_by_stem.keys()) - set(lbl_by_stem.keys())
        lbls_without_img = set(lbl_by_stem.keys()) - set(img_by_stem.keys())

        corrupt_imgs = []
        size_counter = Counter()
        mode_counter = Counter()
        split_hashes = set()

        empty_labels = 0
        single_class_imgs = Counter()
        multi_class_imgs = 0
        multi_class_combos = Counter()
        bbox_per_class = Counter()
        boxes_per_img_counter = Counter()

        bad_lines = 0
        polygon_lines = 0
        out_of_range_lines = 0
        box_areas = []
        box_widths = []
        box_heights = []

        for img_path in img_files:
            # Cek kualitas gambar + MD5 hash
            try:
                raw_bytes = img_path.read_bytes()
                md5_hash = hashlib.md5(raw_bytes).hexdigest()
                split_hashes.add(md5_hash)
                hash_to_splits[md5_hash].add(split)

                if ".rf." in img_path.name:
                    base_name = img_path.name.split(".rf.")[0]
                    rf_base_to_splits[base_name].add(split)

                with Image.open(img_path) as im:
                    size_counter[im.size] += 1
                    mode_counter[im.mode] += 1
                    im.verify()
            except (UnidentifiedImageError, OSError):
                corrupt_imgs.append(img_path.name)

            # Cek file anotasi pasangannya
            lbl_path = lbl_by_stem.get(img_path.stem)
            if lbl_path is None:
                continue

            with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

            if not lines:
                empty_labels += 1
                boxes_per_img_counter[0] += 1
                continue

            if sample_label_shown < 2:
                print(f"  Contoh anotasi ({lbl_path.name}):")
                for ln in lines[:3]:
                    print(f"    {ln}")
                sample_label_shown += 1

            img_classes = []
            valid_box_count = 0

            for ln in lines:
                parts = ln.split()
                if len(parts) < 5:
                    bad_lines += 1
                    continue

                try:
                    cid = int(float(parts[0]))
                    coords = [float(x) for x in parts[1:]]
                except ValueError:
                    bad_lines += 1
                    continue

                if cid not in class_names:
                    out_of_range_lines += 1
                    continue

                if len(parts) == 5:
                    xc, yc, w, h = coords
                    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        out_of_range_lines += 1
                    box_areas.append(w * h)
                    box_widths.append(w)
                    box_heights.append(h)
                else:
                    # Lebih dari 5 kolom biasanya format polygon/segmentation
                    polygon_lines += 1

                img_classes.append(cid)
                bbox_per_class[cid] += 1
                total_bbox_per_class[cid] += 1
                valid_box_count += 1

            boxes_per_img_counter[valid_box_count] += 1

            unique_cls = sorted(set(img_classes))
            if len(unique_cls) == 0:
                empty_labels += 1
            elif len(unique_cls) == 1:
                single_class_imgs[unique_cls[0]] += 1
                total_single_class_imgs[unique_cls[0]] += 1
            else:
                multi_class_imgs += 1
                combo = " + ".join(class_names[c] for c in unique_cls)
                multi_class_combos[combo] += 1

        # Rekap per split
        within_split_dups = len(img_files) - len(corrupt_imgs) - len(split_hashes)
        total_summary["images"] += len(img_files)
        total_summary["corrupt"] += len(corrupt_imgs)
        total_summary["empty_labels"] += empty_labels
        total_summary["missing_label_file"] += len(imgs_without_lbl)
        total_summary["multi_class_imgs"] += multi_class_imgs

        print(f"  Jumlah gambar            : {len(img_files)}")
        print(f"  Jumlah file label (.txt) : {len(lbl_files)}")
        print(f"  Gambar tanpa file label  : {len(imgs_without_lbl)}")
        print(f"  Label tanpa file gambar  : {len(lbls_without_img)}")
        print(f"  Gambar rusak/corrupt     : {len(corrupt_imgs)}")
        if corrupt_imgs:
            print(f"    Contoh file rusak      : {corrupt_imgs[:5]}")
        print(f"  Duplikat persis internal : {max(0, within_split_dups)}")
        print(f"  Mode warna (top 3)       : {mode_counter.most_common(3)}")
        print(f"  Resolusi gambar (top 3)  : {size_counter.most_common(3)}")
        print(f"  Label kosong (0 objek)   : {empty_labels}")
        print(f"  Baris invalid / polygon  : invalid={bad_lines}, polygon={polygon_lines}, out_of_range={out_of_range_lines}")
        print(f"  Distribusi objek/gambar  : 0={boxes_per_img_counter[0]}, 1={boxes_per_img_counter[1]}, >=2={sum(v for k, v in boxes_per_img_counter.items() if k >= 2)}")
        print(f"  Gambar 1 kelas (unik)    : {sum(single_class_imgs.values())}")
        print(f"  Gambar multi-kelas       : {multi_class_imgs}")
        if multi_class_combos:
            print("    Kombinasi multi-kelas teratas:")
            for combo, cnt in multi_class_combos.most_common(5):
                print(f"      - {combo}: {cnt} gambar")

        print("  Rincian per kelas di split ini (gambar 1-kelas | total objek/bbox):")
        for cid in sorted(class_names.keys()):
            print(f"    [{cid}] {class_names[cid]:<28} : {single_class_imgs[cid]:>5} gambar | {bbox_per_class[cid]:>5} bbox")

        if box_areas:
            small_boxes = sum(1 for a in box_areas if a < 0.05)
            large_boxes = sum(1 for a in box_areas if a >= 0.50)
            print(
                f"  Statistik luas bbox (rasio): min={min(box_areas):.3f}, "
                f"median={statistics.median(box_areas):.3f}, "
                f"mean={statistics.mean(box_areas):.3f}, max={max(box_areas):.3f}"
            )
            print(
                f"  Box sangat kecil (<5% luas): {small_boxes} | "
                f"Box besar (>=50% luas): {large_boxes}"
            )

    # Ringkasan global & cek data leakage
    print("\n" + "=" * 65)
    print("4. RINGKASAN GLOBAL & DETEKSI POTENSI DATA LEAKAGE")
    print("=" * 65)
    print(f"  Total gambar semua split      : {total_summary['images']}")
    print(f"  Total gambar rusak            : {total_summary['corrupt']}")
    print(f"  Total gambar tanpa file label : {total_summary['missing_label_file']}")
    print(f"  Total gambar berlabel kosong  : {total_summary['empty_labels']}")
    print(f"  Total gambar 1 kelas unik     : {sum(total_single_class_imgs.values())}")
    print(f"  Total gambar multi-kelas      : {total_summary['multi_class_imgs']}")

    print("\n  Total keseluruhan per kelas:")
    for cid in sorted(class_names.keys()):
        print(f"    [{cid}] {class_names[cid]:<28} : {total_single_class_imgs[cid]:>5} gambar 1-kelas | {total_bbox_per_class[cid]:>5} bbox")

    cross_md5 = Counter(
        tuple(sorted(sp)) for sp in hash_to_splits.values() if len(sp) > 1
    )
    print(f"\n  MD5 persis sama LINTAS split  : {sum(cross_md5.values())} hash unik")
    for combo, cnt in cross_md5.most_common():
        print(f"    - muncul di {combo}: {cnt} gambar unik")

    cross_rf = Counter(
        tuple(sorted(sp)) for sp in rf_base_to_splits.values() if len(sp) > 1
    )
    print(f"  Nama dasar '.rf.' LINTAS split: {sum(cross_rf.values())} foto asal unik")
    for combo, cnt in cross_rf.most_common():
        print(f"    - muncul di {combo}: {cnt} foto asal")


if __name__ == "__main__":
    inspect_dataset()