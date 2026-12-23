from pathlib import Path
from datetime import datetime
import json
import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from src.preprocessing import get_preprocessing_config
    from src.feature_extraction import (
        extract_dataset_features,
        get_feature_config,
        get_feature_dimensions,
    )
except ImportError:
    from preprocessing import get_preprocessing_config
    from feature_extraction import (
        extract_dataset_features,
        get_feature_config,
        get_feature_dimensions,
    )

# Path utama proyek
METADATA_PATH = Path("data/processed/metadata.csv")
DATASET_SUMMARY_PATH = Path("data/processed/dataset_summary.json")
CACHE_PATH = Path("data/processed/features_cache/hog_color_features.npz")
MODEL_PATH = Path("models/svm_model.pkl")
SUMMARY_JSON_PATH = Path("models/training_summary.json")

RANDOM_STATE = 42
CV_FOLDS = 3


def load_or_extract_features(
    df: pd.DataFrame,
    class_names: list[str],
    pp_cfg: dict,
    feat_cfg: dict,
) -> dict:
    """
    Mengekstrak fitur hog_color sekali saja untuk train, valid, dan test lalu
    menyimpannya ke cache .npz.
    Catatan: data TEST hanya disimpan agar Tahap 6 (evaluate.py) cepat berjalan,
    dan TIDAK PERNAH digunakan selama ablation, tuning, atau kalibrasi di skrip ini.
    """
    dims = get_feature_dimensions(
        hog_params=feat_cfg["hog_params"],
        color_params=feat_cfg["color_params"],
        target_size=tuple(pp_cfg["target_size"]),
    )
    hog_dim = dims["hog_only"]
    color_dim = dims["color_only"]

    if CACHE_PATH.exists():
        print(f"\n[CACHE] Memuat matriks fitur dari: {CACHE_PATH.as_posix()}")
        cached = np.load(CACHE_PATH, allow_pickle=False)
        data = {key: cached[key] for key in cached.files}
        cached_classes = data["class_names"].tolist()
        if (
            cached_classes == class_names
            and int(data["hog_dim"]) == hog_dim
            and int(data["color_dim"]) == color_dim
        ):
            print(
                f"   Train: {data['X_train'].shape} | "
                f"Valid: {data['X_valid'].shape} | "
                f"Test: {data['X_test'].shape} (disimpan, tidak disentuh)"
            )
            return data
        print("[PERINGATAN] Cache lama tidak cocok dengan konfigurasi aktif. Mengekstrak ulang...")

    print("\n1. EKSTRAKSI FITUR DATASET (sekali saja, otomatis disimpan ke cache)...")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "class_names": np.asarray(class_names, dtype=str),
        "hog_dim": np.asarray(hog_dim, dtype=np.int32),
        "color_dim": np.asarray(color_dim, dtype=np.int32),
    }

    for split in ("train", "valid", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        filepaths = sub["filepath"].astype(str).tolist()
        y_all = sub["class_id"].to_numpy(dtype=np.int32)
        groups_all = sub["source_image"].astype(str).to_numpy(dtype=str)

        print(f"\n   Memproses split {split.upper()} ({len(filepaths)} gambar)...")
        X, failed_idx = extract_dataset_features(
            filepaths=filepaths,
            mode="hog_color",
            preprocessing_config=pp_cfg,
            hog_params=feat_cfg["hog_params"],
            color_params=feat_cfg["color_params"],
            verbose_every=1000,
        )

        if failed_idx:
            keep_mask = np.ones(len(filepaths), dtype=bool)
            keep_mask[failed_idx] = False
            y = y_all[keep_mask]
            groups = groups_all[keep_mask]
            kept_paths = np.asarray(filepaths, dtype=str)[keep_mask]
        else:
            y = y_all
            groups = groups_all
            kept_paths = np.asarray(filepaths, dtype=str)

        data[f"X_{split}"] = X.astype(np.float32)
        data[f"y_{split}"] = y
        data[f"g_{split}"] = groups
        data[f"paths_{split}"] = kept_paths

    np.savez_compressed(CACHE_PATH, **data)
    size_mb = CACHE_PATH.stat().st_size / (1024 * 1024)
    print(f"\n   Cache fitur tersimpan di: {CACHE_PATH.as_posix()} ({size_mb:.1f} MB)")
    return data


def slice_features(X: np.ndarray, mode: str, hog_dim: int) -> np.ndarray:
    """Memilih blok fitur tanpa perlu membaca gambar ulang."""
    if mode == "hog_only":
        return X[:, :hog_dim]
    if mode == "color_only":
        return X[:, hog_dim:]
    if mode == "hog_color":
        return X
    raise ValueError(f"Mode fitur tidak dikenal: {mode}")


def run_feature_ablation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    hog_dim: int,
) -> tuple[list[dict], str]:
    """
    Membandingkan mode hog_only, color_only, dan hog_color menggunakan model
    SVM baseline (Linear & RBF) yang dievaluasi pada split VALID.
    """
    print("\n" + "=" * 68)
    print("2. EKSPERIMEN PERBANDINGAN FITUR (ABLATION STUDY PADA VALID)")
    print("=" * 68)

    configs = [
        ("linear", {"kernel": "linear", "C": 0.1}),
        ("rbf", {"kernel": "rbf", "C": 1.0, "gamma": "scale"}),
    ]
    results = []
    best_per_mode = {}

    for mode in ("hog_only", "color_only", "hog_color"):
        X_tr_m = slice_features(X_train, mode, hog_dim)
        X_va_m = slice_features(X_valid, mode, hog_dim)
        best_f1_mode = -1.0

        for label_k, svm_kwargs in configs:
            t0 = time.perf_counter()
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    class_weight="balanced",
                    cache_size=500,
                    random_state=RANDOM_STATE,
                    **svm_kwargs,
                )),
            ])
            pipe.fit(X_tr_m, y_train)
            y_pred = pipe.predict(X_va_m)
            elapsed = time.perf_counter() - t0

            acc = float(accuracy_score(y_valid, y_pred))
            f1_mac = float(f1_score(y_valid, y_pred, average="macro"))
            f1_wt = float(f1_score(y_valid, y_pred, average="weighted"))

            results.append({
                "mode": mode,
                "n_features": int(X_tr_m.shape[1]),
                "kernel": label_k,
                "params": svm_kwargs,
                "valid_accuracy": round(acc, 4),
                "valid_f1_macro": round(f1_mac, 4),
                "valid_f1_weighted": round(f1_wt, 4),
                "train_time_sec": round(elapsed, 2),
            })

            print(
                f"   [{mode:<10} | {X_tr_m.shape[1]:>4} fitur | {label_k:<6}] "
                f"Acc={acc:.4f} | F1-Macro={f1_mac:.4f} | F1-Weighted={f1_wt:.4f} ({elapsed:.1f} dtk)"
            )
            best_f1_mode = max(best_f1_mode, f1_mac)

        best_per_mode[mode] = best_f1_mode

    # Metodologi utama: HOG adalah fitur utama; tambahkan warna jika membantu
    if best_per_mode["hog_color"] >= best_per_mode["hog_only"]:
        selected_mode = "hog_color"
    else:
        selected_mode = "hog_only"

    print(f"\n   Ringkasan F1-Macro terbaik per mode (VALID):")
    for m, score in best_per_mode.items():
        print(f"     - {m:<10}: {score:.4f}")
    print(f"   Mode dipilih untuk tuning (HOG utama + warna jika bermanfaat): {selected_mode}")

    if best_per_mode["color_only"] > best_per_mode[selected_mode]:
        print(
            "\n   [CATATAN PENTING] Mode 'color_only' mengungguli gabungan di baseline!\n"
            "   Ini bisa terjadi karena 3.780 fitur HOG mendominasi 130 fitur warna\n"
            "   setelah StandardScaler. Simpan output ini untuk kita evaluasi bersama."
        )

    return results, selected_mode


def run_grid_search(
    X_train_sel: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[GridSearchCV, list[dict]]:
    """
    Melakukan GridSearchCV pada split TRAIN menggunakan StratifiedGroupKFold
    agar potongan daun dari foto asal yang sama tidak bocor antar fold.
    """
    print("\n" + "=" * 68)
    print("3. HYPERPARAMETER TUNING SVM (GridSearchCV — StratifiedGroupKFold)")
    print("=" * 68)

    n_features = X_train_sel.shape[1]
    gamma_base = 1.0 / float(n_features)
    gamma_low = round(gamma_base * 0.3, 6)
    gamma_high = round(gamma_base * 2.5, 6)

    param_grid = [
        {
            "svm__kernel": ["linear"],
            "svm__C": [0.001, 0.01, 0.1, 1.0],
        },
        {
            "svm__kernel": ["rbf"],
            "svm__C": [1.0, 5.0, 10.0],
            "svm__gamma": ["scale", gamma_low, gamma_high],
        },
    ]

    total_candidates = sum(
        np.prod([len(v) for v in block.values()]) for block in param_grid
    )
    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    print(f"   Jumlah fitur terpilih : {n_features}")
    print(f"   Kandidat parameter    : {int(total_candidates)} kombinasi x {CV_FOLDS} fold = {int(total_candidates) * CV_FOLDS} model")
    print(f"   CPU core paralel      : {n_jobs} (menyisakan 1 core agar laptop tetap lancar)")
    print(f"   Scoring utama         : f1_macro | class_weight='balanced'")
    print(f"   Nilai gamma RBF       : ['scale' (~{gamma_base:.6f}), {gamma_low}, {gamma_high}]")
    print("\n   Proses tuning dimulai (mohon tunggu beberapa menit)...")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            class_weight="balanced",
            cache_size=500,
            probability=False,
            random_state=RANDOM_STATE,
        )),
    ])

    cv = StratifiedGroupKFold(n_splits=CV_FOLDS)
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        verbose=2,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    grid.fit(X_train_sel, y_train, groups=groups_train)
    elapsed = time.perf_counter() - t0

    print(f"\n   GridSearchCV selesai dalam {elapsed:.1f} detik ({elapsed / 60:.1f} menit).")
    print(f"   Parameter terbaik : {grid.best_params_}")
    print(f"   CV F1-Macro terbaik: {grid.best_score_:.4f}")

    # Susun tabel hasil tuning terurut dari skor tertinggi
    cv_df = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    grid_summary = []
    print("\n   5 Kombinasi Parameter Terbaik:")
    print(f"   {'Rank':<4} | {'Kernel':<6} | {'C':<6} | {'Gamma':<10} | {'Train F1':>8} | {'CV F1':>8} | {'Std':>6} | {'Waktu(s)':>8}")
    print("   " + "-" * 74)

    for _, row in cv_df.iterrows():
        params = row["params"]
        clean_params = {
            k: (v if isinstance(v, (str, int, float)) else str(v))
            for k, v in params.items()
        }
        entry = {
            "rank": int(row["rank_test_score"]),
            "params": clean_params,
            "mean_train_f1_macro": round(float(row["mean_train_score"]), 4),
            "mean_cv_f1_macro": round(float(row["mean_test_score"]), 4),
            "std_cv_f1_macro": round(float(row["std_test_score"]), 4),
            "mean_fit_time_sec": round(float(row["mean_fit_time"]), 2),
        }
        grid_summary.append(entry)

    for entry in grid_summary[:5]:
        p = entry["params"]
        print(
            f"   {entry['rank']:<4} | {p.get('svm__kernel', '-'):<6} | "
            f"{str(p.get('svm__C', '-')):<6} | {str(p.get('svm__gamma', '-')):<10} | "
            f"{entry['mean_train_f1_macro']:>8.4f} | {entry['mean_cv_f1_macro']:>8.4f} | "
            f"{entry['std_cv_f1_macro']:>6.4f} | {entry['mean_fit_time_sec']:>8.2f}"
        )

    return grid, grid_summary


def build_calibrated_model(best_pipeline: Pipeline, X_valid_sel: np.ndarray, y_valid: np.ndarray):
    """
    Melakukan kalibrasi probabilitas (Platt Scaling / Sigmoid) menggunakan data VALID
    tanpa menyentuh data TEST. Mendukung Scikit-learn versi baru (FrozenEstimator)
    maupun versi lama (cv='prefit').
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from sklearn.frozen import FrozenEstimator
            cal_model = CalibratedClassifierCV(
                estimator=FrozenEstimator(best_pipeline),
                method="sigmoid",
            )
            cal_method = "FrozenEstimator + sigmoid (Platt Scaling pada VALID)"
        except ImportError:
            cal_model = CalibratedClassifierCV(
                estimator=best_pipeline,
                method="sigmoid",
                cv="prefit",
            )
            cal_method = "cv='prefit' + sigmoid (Platt Scaling pada VALID)"

        cal_model.fit(X_valid_sel, y_valid)
    return cal_model, cal_method


def main():
    print("=" * 68)
    print("TRAINING & HYPERPARAMETER TUNING SVM — PALMORA AI")
    print("=" * 68)

    if not METADATA_PATH.exists() or not DATASET_SUMMARY_PATH.exists():
        print("[ERROR] metadata.csv atau dataset_summary.json tidak ditemukan.")
        print("Pastikan Tahap 2 (python src/prepare_dataset.py) sudah dijalankan.")
        return

    with open(DATASET_SUMMARY_PATH, "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    class_names = ds_summary["class_names"]
    df = pd.read_csv(METADATA_PATH)

    pp_cfg = get_preprocessing_config()
    feat_cfg_full = get_feature_config(mode="hog_color")

    # 1. Ekstrak atau muat cache fitur
    data = load_or_extract_features(df, class_names, pp_cfg, feat_cfg_full)
    hog_dim = int(data["hog_dim"])
    color_dim = int(data["color_dim"])

    X_train, y_train, g_train = data["X_train"], data["y_train"], data["g_train"]
    X_valid, y_valid = data["X_valid"], data["y_valid"]

    # 2. Ablation study fitur (HOG saja vs Warna saja vs HOG + Warna) pada VALID
    ablation_results, selected_mode = run_feature_ablation(
        X_train, y_train, X_valid, y_valid, hog_dim
    )

    X_train_sel = slice_features(X_train, selected_mode, hog_dim)
    X_valid_sel = slice_features(X_valid, selected_mode, hog_dim)

    # 3. Hyperparameter tuning SVM pada TRAIN dengan StratifiedGroupKFold
    grid, grid_summary = run_grid_search(X_train_sel, y_train, g_train)
    best_pipeline = grid.best_estimator_

    # 4. Verifikasi pada VALID & kalibrasi probabilitas (TEST tetap tidak disentuh!)
    print("\n" + "=" * 68)
    print("4. VERIFIKASI VALID & KALIBRASI PROBABILITAS")
    print("=" * 68)
    y_val_pred_raw = best_pipeline.predict(X_valid_sel)
    val_acc_raw = float(accuracy_score(y_valid, y_val_pred_raw))
    val_f1_mac_raw = float(f1_score(y_valid, y_val_pred_raw, average="macro"))
    val_f1_wt_raw = float(f1_score(y_valid, y_val_pred_raw, average="weighted"))

    print(
        f"   SVM Terbaik (Raw OvO) pada VALID  : "
        f"Acc={val_acc_raw:.4f} | F1-Macro={val_f1_mac_raw:.4f} | F1-Weighted={val_f1_wt_raw:.4f}"
    )

    calibrated_model, cal_method = build_calibrated_model(best_pipeline, X_valid_sel, y_valid)
    y_val_proba = calibrated_model.predict_proba(X_valid_sel)
    val_logloss = float(log_loss(y_valid, y_val_proba, labels=list(range(len(class_names)))))
    print(f"   Metode kalibrasi                  : {cal_method}")
    print(f"   Multi-class Log Loss (VALID)      : {val_logloss:.4f}")
    print("   (Catatan: Probabilitas terkalibrasi bersifat estimasi statistik, bukan diagnosis pasti.)")

    # 5. Simpan artifact lengkap menggunakan Joblib
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    selected_feat_cfg = get_feature_config(
        mode=selected_mode,
        hog_params=feat_cfg_full["hog_params"],
        color_params=feat_cfg_full["color_params"],
    )

    best_params_clean = {
        k: (v if isinstance(v, (str, int, float)) else str(v))
        for k, v in grid.best_params_.items()
    }

    artifact = {
        "pipeline": best_pipeline,
        "calibrated_model": calibrated_model,
        "class_names": class_names,
        "feature_mode": selected_mode,
        "feature_dim": int(X_train_sel.shape[1]),
        "hog_dim": hog_dim,
        "color_dim": color_dim,
        "preprocessing_config": pp_cfg,
        "feature_config": selected_feat_cfg,
        "best_params": best_params_clean,
        "best_kernel": str(best_params_clean.get("svm__kernel", "unknown")),
        "cv_scoring": "f1_macro",
        "cv_folds": CV_FOLDS,
        "cv_best_score": round(float(grid.best_score_), 4),
        "ablation_results": ablation_results,
        "grid_results": grid_summary,
        "valid_metrics": {
            "accuracy": round(val_acc_raw, 4),
            "f1_macro": round(val_f1_mac_raw, 4),
            "f1_weighted": round(val_f1_wt_raw, 4),
            "calibrated_log_loss": round(val_logloss, 4),
        },
        "calibration_method": cal_method,
        "dataset_splits": {
            "train": int(len(y_train)),
            "valid": int(len(y_valid)),
            "test_held_out": int(len(data["y_test"])),
        },
        "sklearn_version": sklearn.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    joblib.dump(artifact, MODEL_PATH, compress=3)
    model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

    summary_json = {
        k: v for k, v in artifact.items()
        if k not in ("pipeline", "calibrated_model")
    }
    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 68)
    print("TRAINING SELESAI & MODEL BERHASIL DISIMPAN")
    print("=" * 68)
    print(f"   Model artifact (Joblib) : {MODEL_PATH.as_posix()} ({model_size_mb:.2f} MB)")
    print(f"   Ringkasan eksperimen    : {SUMMARY_JSON_PATH.as_posix()}")
    print(f"   Mode fitur terpilih     : {selected_mode} ({X_train_sel.shape[1]} fitur)")
    print(f"   Model terbaik           : {best_params_clean}")
    print(f"   Data TEST (710 sampel)  : Tetap murni & siap dievaluasi pada TAHAP 6.")


if __name__ == "__main__":
    main()