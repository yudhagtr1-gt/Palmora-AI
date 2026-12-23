from pathlib import Path
import json
import time
import cv2
import joblib
import numpy as np
from skimage import exposure

try:
    from src.feature_extraction import extract_features
except ImportError:
    from feature_extraction import extract_features


# Path default artefak model & hasil evaluasi
DEFAULT_MODEL_PATH = Path("models/svm_model.pkl")
DEFAULT_EVAL_JSON_PATH = Path("models/evaluation_results.json")

# Kelompok kelas yang paling sering tertukar menurut evaluasi TEST (60,5% dari total error)
AMBIGUOUS_DEFICIENCY_GROUP = {"Boron", "Kalium", "Mg"}

# Basis pengetahuan agronomis kelapa sawit untuk tampilan hasil deteksi
CLASS_INFO: dict[str, dict] = {
    "Healthy": {
        "display_name": "Sehat (Healthy)",
        "short_label": "Healthy",
        "status": "Kondisi Normal",
        "accent_color": "#1B4332",
        "badge_bg": "#D8F3DC",
        "badge_text": "#1B4332",
        "summary": (
            "Helaian daun tidak menunjukkan indikasi klorosis, nekrosis, atau "
            "kelainan bentuk yang mengarah pada defisiensi hara utama."
        ),
        "symptoms": [
            "Warna hijau merata di sepanjang helaian daun.",
            "Permukaan dan tepi daun tampak utuh tanpa bercak menguning mencolok.",
            "Struktur dan arah tepi helaian daun seragam.",
        ],
        "recommendations": [
            "Pertahankan jadwal pemupukan berimbang dan monitoring rutin tiap blok kebun.",
            "Jaga kelembapan tanah serta drainase lahan agar penyerapan hara tetap stabil.",
            "Lakukan pengambilan sampel daun berkala untuk memastikan kecukupan hara jangka panjang.",
        ],
        "nutrient_note": "Tidak terindikasi kebutuhan koreksi hara khusus.",
    },
    "Nitrogen": {
        "display_name": "Defisiensi Nitrogen (N)",
        "short_label": "Nitrogen",
        "status": "Terindikasi Defisiensi",
        "accent_color": "#B45309",
        "badge_bg": "#FEF3C7",
        "badge_text": "#92400E",
        "summary": (
            "Ciri visual mengarah pada kekurangan Nitrogen yang umumnya ditandai "
            "oleh menguningnya daun secara menyeluruh akibat rendahnya produksi klorofil."
        ),
        "symptoms": [
            "Klorosis (menguning) merata pada seluruh helaian, terutama daun tua.",
            "Warna hijau daun tampak pucat atau kuning kehijauan dibanding daun sehat.",
            "Pada kondisi lanjut, pelepah terlihat kurang vigor dan pertumbuhan melambat.",
        ],
        "recommendations": [
            "Periksa kondisi gulma dan drainase blok karena genangan air menghambat serapan Nitrogen.",
            "Evaluasi riwayat aplikasi pupuk sumber Nitrogen pada rotasi pemupukan terakhir.",
            "Konfirmasi tingkat hara melalui analisis daun/tanah bersama agronomis sebelum menyesuaikan dosis.",
        ],
        "nutrient_note": "Sumber hara umum: Urea atau ZA (dosis disesuaikan hasil uji laboratorium).",
    },
    "Kalium": {
        "display_name": "Defisiensi Kalium (K)",
        "short_label": "Kalium",
        "status": "Terindikasi Defisiensi",
        "accent_color": "#C2410C",
        "badge_bg": "#FFEDD5",
        "badge_text": "#9A3412",
        "summary": (
            "Ciri warna dan tekstur mengarah pada kekurangan Kalium yang sering "
            "memunculkan bercak kuning-oranye hingga pengeringan pada tepi helaian daun."
        ),
        "symptoms": [
            "Muncul bercak kekuningan hingga oranye (orange spotting) pada helaian daun.",
            "Perubahan warna cenderung dimulai dari ujung atau tepi helaian daun tua.",
            "Pada tahap berat, tepi daun tampak mengering kecokelatan (nekrosis).",
        ],
        "recommendations": [
            "Amati daun pelepah ke-17 atau daun tua lain di sekitar pohon untuk melihat penyebaran gejala.",
            "Periksa apakah kondisi lahan berpasir atau gambut yang lebih rentan pencucian Kalium.",
            "Lakukan verifikasi lapangan karena gejala visual Kalium kerap mirip dengan Magnesium atau Boron.",
        ],
        "nutrient_note": "Sumber hara umum: MOP/KCl (dosis disesuaikan hasil uji laboratorium).",
    },
    "Mg": {
        "display_name": "Defisiensi Magnesium (Mg)",
        "short_label": "Mg",
        "status": "Terindikasi Defisiensi",
        "accent_color": "#A16207",
        "badge_bg": "#FEF9C3",
        "badge_text": "#854D0E",
        "summary": (
            "Ciri visual mengarah pada kekurangan Magnesium yang biasanya tampak "
            "sebagai klorosis di bagian daun yang paling banyak terpapar sinar matahari."
        ),
        "symptoms": [
            "Helaian daun menguning di antara tulang daun (klorosis interveinal).",
            "Sisi helaian yang terpapar cahaya langsung umumnya lebih kuning dibanding sisi ternaungi.",
            "Gradasi warna hijau ke kuning terlihat lebih kontras pada daun tua.",
        ],
        "recommendations": [
            "Bandingkan sisi helaian daun yang ternaungi dan yang terkena cahaya langsung di lapangan.",
            "Periksa keseimbangan rasio Kalium dan Magnesium karena kelebihan K dapat menekan serapan Mg.",
            "Lakukan uji jaringan daun (LSU) sebelum penyesuaian pemupukan untuk membedakan dari defisiensi K/Boron.",
        ],
        "nutrient_note": "Sumber hara umum: Kieserite atau Dolomit (dosis disesuaikan hasil uji laboratorium).",
    },
    "Boron": {
        "display_name": "Defisiensi Boron (B)",
        "short_label": "Boron",
        "status": "Terindikasi Defisiensi",
        "accent_color": "#9F1239",
        "badge_bg": "#FFE4E6",
        "badge_text": "#9F1239",
        "summary": (
            "Ciri visual mengarah pada kekurangan unsur hara mikro Boron yang "
            "dapat memengaruhi bentuk ujung daun muda serta warna helaian."
        ),
        "symptoms": [
            "Ujung helaian daun cenderung kaku, mengerut, atau melengkung (hook leaf).",
            "Pada beberapa kasus muncul perubahan warna kekuningan di pinggir/ujung daun.",
            "Anak daun pada pelepah muda dapat terlihat memendek atau tidak simetris.",
        ],
        "recommendations": [
            "Periksa langsung pelepah muda di bagian tajuk atas untuk memastikan gejala fisik khas Boron.",
            "Waspadai pemberian Boron berlebihan karena unsur mikro memiliki rentang aman yang sempit.",
            "Sangat disarankan konfirmasi laboratorium mengingat profil warna Boron sering beririsan dengan Mg dan Kalium.",
        ],
        "nutrient_note": "Sumber hara umum: Borate / HGFB (pengaplikasian wajib mengacu rekomendasi agronomis).",
    },
}


def load_evaluation_results(eval_json_path: str | Path = DEFAULT_EVAL_JSON_PATH) -> dict | None:
    """Membaca file hasil evaluasi aktual JSON untuk halaman Dashboard & Performa Model."""
    path = Path(eval_json_path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _classify_confidence(probability: float) -> str:
    if probability >= 0.75:
        return "Tinggi"
    if probability >= 0.50:
        return "Sedang"
    return "Rendah"


def _compute_image_stats(rgb_uint8: np.ndarray, hue_bins: int = 32) -> dict:
    """Menghitung rata-rata kanal RGB/HSV dan histogram Hue ternormalisasi untuk visualisasi UI."""
    hsv_u8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv_u8[:, :, 0]], [0], None, [int(hue_bins)], [0, 180]).flatten().astype(np.float32)
    total = float(h_hist.sum())
    if total > 0.0:
        h_hist /= total

    return {
        "mean_r": round(float(rgb_uint8[:, :, 0].mean()), 1),
        "mean_g": round(float(rgb_uint8[:, :, 1].mean()), 1),
        "mean_b": round(float(rgb_uint8[:, :, 2].mean()), 1),
        "mean_h": round(float(hsv_u8[:, :, 0].mean()), 1),
        "mean_s": round(float(hsv_u8[:, :, 1].mean()), 1),
        "mean_v": round(float(hsv_u8[:, :, 2].mean()), 1),
        "hue_hist": h_hist,
        "hue_bins": int(hue_bins),
    }


def _render_hog_rgb(hog_image: np.ndarray | None) -> np.ndarray | None:
    """Mengubah matriks gradien HOG 2D menjadi citra RGB uint8 siap tampil di Streamlit."""
    if hog_image is None:
        return None
    max_val = float(np.max(hog_image))
    if max_val <= 1e-8:
        rescaled = np.zeros_like(hog_image, dtype=np.uint8)
    else:
        rescaled = exposure.rescale_intensity(
            hog_image, in_range=(0.0, max_val), out_range=(0, 255)
        ).astype(np.uint8)
    hog_bgr = cv2.applyColorMap(rescaled, cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(hog_bgr, cv2.COLOR_BGR2RGB)


class PalmoraPredictor:
    """
    Pembungkus inferensi end-to-end untuk model SVM Palmora AI.
    Seluruh parameter preprocessing dan ekstraksi fitur dibaca langsung
    dari artifact svm_model.pkl agar 100% konsisten dengan tahap training.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"File model tidak ditemukan di '{self.model_path.as_posix()}'. "
                "Jalankan 'python src/train.py' terlebih dahulu."
            )

        self.artifact = joblib.load(self.model_path)
        self.pipeline = self.artifact["pipeline"]
        self.calibrated_model = self.artifact["calibrated_model"]
        self.class_names: list[str] = list(self.artifact["class_names"])
        self.feature_mode: str = str(self.artifact["feature_mode"])
        self.feature_dim: int = int(self.artifact["feature_dim"])
        self.hog_dim: int = int(self.artifact.get("hog_dim", 0))
        self.color_dim: int = int(self.artifact.get("color_dim", 0))
        self.preprocessing_config: dict = dict(self.artifact["preprocessing_config"])
        self.feature_config: dict = dict(self.artifact["feature_config"])
        self.model_size_mb: float = round(self.model_path.stat().st_size / (1024 * 1024), 2)

    def get_model_info(self) -> dict:
        """Mengembalikan ringkasan metadata model untuk panel informasi UI."""
        return {
            "model_path": self.model_path.as_posix(),
            "model_size_mb": self.model_size_mb,
            "class_names": self.class_names,
            "feature_mode": self.feature_mode,
            "feature_dim": self.feature_dim,
            "hog_dim": self.hog_dim,
            "color_dim": self.color_dim,
            "best_kernel": str(self.artifact.get("best_kernel", "unknown")),
            "best_params": dict(self.artifact.get("best_params", {})),
            "calibration_method": str(self.artifact.get("calibration_method", "")),
            "cv_best_score": float(self.artifact.get("cv_best_score", 0.0)),
            "valid_metrics": dict(self.artifact.get("valid_metrics", {})),
            "dataset_splits": dict(self.artifact.get("dataset_splits", {})),
            "sklearn_version": str(self.artifact.get("sklearn_version", "")),
            "created_at": str(self.artifact.get("created_at", "")),
        }

    def _build_ambiguity_note(
        self,
        predicted_class: str,
        calibrated_top_class: str,
        top1_prob: float,
        margin: float,
        raw_calibrated_match: bool,
    ) -> str | None:
        notes = []

        if not raw_calibrated_match:
            notes.append(
                f"Prediksi SVM mentah ({predicted_class}) sedikit berbeda dari kelas probabilitas "
                f"tertinggi ({calibrated_top_class}). Ini menandakan sampel berada dekat batas keputusan."
            )
        if top1_prob < 0.50:
            notes.append(
                "Tingkat keyakinan terkalibrasi tergolong rendah (<50%). Pastikan foto fokus pada "
                "satu helai daun dengan pencahayaan merata, atau lakukan pemeriksaan langsung."
            )
        elif margin < 0.15:
            if predicted_class in AMBIGUOUS_DEFICIENCY_GROUP:
                notes.append(
                    "Selisih probabilitas dua kelas teratas cukup tipis (<15%). Pada evaluasi model, "
                    "kelas Boron, Kalium, dan Mg memiliki kemiripan profil warna sehingga dianjurkan "
                    "verifikasi gejala fisik lapangan atau uji laboratorium."
                )
            else:
                notes.append(
                    "Selisih probabilitas dua kelas teratas cukup tipis (<15%). Pertimbangkan "
                    "mengunggah foto pembanding dengan sudut atau pencahayaan lebih jelas."
                )

        return " ".join(notes) if notes else None

    def predict(self, image_input) -> dict:
        """
        Menjalankan pipeline lengkap: preprocessing -> ekstraksi fitur ->
        prediksi Raw SVM -> probabilitas terkalibrasi -> pengayaan info UI.
        """
        t0 = time.perf_counter()

        details = extract_features(
            image_input=image_input,
            mode=self.feature_mode,
            preprocessing_config=self.preprocessing_config,
            hog_params=self.feature_config.get("hog_params"),
            color_params=self.feature_config.get("color_params"),
            return_details=True,
        )

        features = details["features"]
        if features.shape[0] != self.feature_dim:
            raise ValueError(
                f"Dimensi fitur tidak cocok dengan model: diperoleh {features.shape[0]}, "
                f"dibutuhkan {self.feature_dim}."
            )

        X_input = features.reshape(1, -1)

        # 1. Prediksi utama dari Raw SVM Pipeline (konsisten dengan evaluasi TEST)
        raw_class_id = int(self.pipeline.predict(X_input)[0])
        predicted_class = self.class_names[raw_class_id]

        # 2. Skor margin OvR SVM mentah (opsional untuk informasi teknis)
        decision_scores = None
        if hasattr(self.pipeline, "decision_function"):
            raw_scores = np.asarray(self.pipeline.decision_function(X_input)).ravel()
            if raw_scores.shape[0] == len(self.class_names):
                decision_scores = {
                    cname: round(float(val), 4)
                    for cname, val in zip(self.class_names, raw_scores)
                }

        # 3. Estimasi probabilitas terkalibrasi (Platt Scaling)
        proba_arr = np.asarray(self.calibrated_model.predict_proba(X_input)[0], dtype=np.float64)
        cal_classes = getattr(self.calibrated_model, "classes_", list(range(len(self.class_names))))
        proba_by_class: dict[str, float] = {}
        for cid, prob in zip(cal_classes, proba_arr):
            cname = self.class_names[int(cid)]
            proba_by_class[cname] = float(prob)

        # Urutkan dari probabilitas tertinggi ke terendah
        sorted_items = sorted(proba_by_class.items(), key=lambda kv: kv[1], reverse=True)
        calibrated_top_class, top1_prob = sorted_items[0]
        top2_prob = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
        margin = float(top1_prob - top2_prob)
        raw_calibrated_match = (predicted_class == calibrated_top_class)

        # Gunakan probabilitas milik kelas prediksi utama sebagai nilai keyakinan ditampilkan
        displayed_prob = proba_by_class[predicted_class]
        confidence_level = _classify_confidence(displayed_prob)

        top_predictions = [
            {
                "class_name": cname,
                "display_name": CLASS_INFO.get(cname, {}).get("display_name", cname),
                "probability": round(prob, 4),
                "probability_pct": round(prob * 100.0, 2),
            }
            for cname, prob in sorted_items
        ]

        ambiguity_note = self._build_ambiguity_note(
            predicted_class=predicted_class,
            calibrated_top_class=calibrated_top_class,
            top1_prob=top1_prob,
            margin=margin,
            raw_calibrated_match=raw_calibrated_match,
        )

        # 4. Data statistik warna & visualisasi untuk Streamlit
        preprocessed = details["preprocessed"]
        hue_bins = int(self.feature_config.get("color_params", {}).get("hsv_bins", (32, 16, 16))[0])
        image_stats = _compute_image_stats(preprocessed["rgb_uint8"], hue_bins=hue_bins)
        hog_rgb = _render_hog_rgb(details.get("hog_image"))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_class": predicted_class,
            "calibrated_top_class": calibrated_top_class,
            "raw_calibrated_match": raw_calibrated_match,
            "confidence": round(displayed_prob, 4),
            "confidence_pct": round(displayed_prob * 100.0, 2),
            "confidence_level": confidence_level,
            "top1_top2_margin": round(margin, 4),
            "probabilities": {k: round(v, 4) for k, v in sorted_items},
            "top_predictions": top_predictions,
            "decision_scores": decision_scores,
            "class_info": CLASS_INFO.get(predicted_class, {}),
            "ambiguity_note": ambiguity_note,
            "image_stats": image_stats,
            "visuals": {
                "original_rgb": preprocessed["original_rgb"],
                "preprocessed_rgb": preprocessed["rgb_uint8"],
                "gray_hog": preprocessed["gray_hog"],
                "hog_rgb": hog_rgb,
            },
            "metadata": {
                "original_size": preprocessed["original_size"],
                "final_size": preprocessed["final_size"],
                "was_rotated": bool(preprocessed["was_rotated"]),
                "feature_dim": int(features.shape[0]),
                "feature_mode": self.feature_mode,
                "inference_time_ms": round(elapsed_ms, 1),
            },
        }


def _run_self_test():
    """Pengujian end-to-end modul prediksi pada 1 sampel TEST per kelas."""
    import pandas as pd

    print("=" * 68)
    print("PENGUJIAN MODUL PREDIKSI — PALMORA AI")
    print("=" * 68)

    t_load = time.perf_counter()
    predictor = PalmoraPredictor()
    load_sec = time.perf_counter() - t_load

    info = predictor.get_model_info()
    print(f"Model dimuat dalam   : {load_sec:.2f} detik ({info['model_size_mb']} MB)")
    print(f"Mode & dimensi fitur : {info['feature_mode']} ({info['feature_dim']} fitur)")
    print(f"Parameter terbaik    : {info['best_params']}")

    eval_data = load_evaluation_results()
    if eval_data:
        raw_m = eval_data["raw_svm_test_metrics"]
        print(
            f"Metrik TEST terbaca  : Acc={raw_m['accuracy']:.4f} | "
            f"F1-Macro={raw_m['f1_macro']:.4f}"
        )

    metadata_path = Path("data/processed/metadata.csv")
    if not metadata_path.exists():
        print(f"[ERROR] {metadata_path} tidak ditemukan untuk uji sampel.")
        return

    df = pd.read_csv(metadata_path)
    test_df = df[df["split"] == "test"]

    print("\nUji prediksi pada 1 sampel TEST acak per kelas:")
    print(f"  {'Aktual':<9} | {'Prediksi':<9} | {'Keyakinan':>9} | {'Level':<7} | {'Match?':<6} | {'Waktu':>8}")
    print("  " + "-" * 62)

    for cname in info["class_names"]:
        sample = test_df[test_df["label"] == cname].sample(n=1, random_state=42).iloc[0]
        res = predictor.predict(sample["filepath"])
        status = "Benar" if res["predicted_class"] == cname else "Salah"
        print(
            f"  {cname:<9} | {res['predicted_class']:<9} | "
            f"{res['confidence_pct']:>8.2f}% | {res['confidence_level']:<7} | "
            f"{status:<6} | {res['metadata']['inference_time_ms']:>6.1f} ms"
        )
        if res["ambiguity_note"]:
            print(f"     Catatan: {res['ambiguity_note']}")

    # Uji penolakan file tidak valid
    try:
        predictor.predict(b"bukan file gambar")
        print("\n[PERINGATAN] Validasi input invalid seharusnya gagal!")
    except ValueError as err:
        print(f"\nUji penolakan input invalid BERHASIL: '{err}'")


if __name__ == "__main__":
    _run_self_test()