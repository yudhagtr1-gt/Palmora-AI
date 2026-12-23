from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

# Path utama proyek
CACHE_PATH = Path("data/processed/features_cache/hog_color_features.npz")
MODEL_PATH = Path("models/svm_model.pkl")
EVAL_JSON_PATH = Path("models/evaluation_results.json")
EVAL_PLOT_DIR = Path("assets/evaluation")

# Palet warna konsisten Palmora AI (Agricultural Tech Minimalist)
PALETTE_PRIMARY = "#1B4332"    # Dark forest green
PALETTE_SECONDARY = "#40916C"  # Soft green
PALETTE_ACCENT = "#95D5B2"     # Sage green
PALETTE_WARN = "#D97706"       # Muted amber (sorotan pembanding)
PALETTE_TEXT = "#1F2933"       # Dark charcoal
PALETTE_GRID = "#E5E7EB"       # Light gray
CLASS_COLORS = ["#1B4332", "#2D6A4F", "#40916C", "#74C69D", "#B08968"]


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


def slice_features(X: np.ndarray, mode: str, hog_dim: int) -> np.ndarray:
    if mode == "hog_only":
        return X[:, :hog_dim]
    if mode == "color_only":
        return X[:, hog_dim:]
    if mode == "hog_color":
        return X
    raise ValueError(f"Mode fitur tidak dikenal: {mode}")


def multiclass_brier_score(y_onehot: np.ndarray, y_proba: np.ndarray) -> float:
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))


def plot_confusion_matrices(
    cm_counts: np.ndarray,
    cm_norm: np.ndarray,
    class_names: list[str],
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    cmap_green = sns.light_palette(PALETTE_PRIMARY, as_cmap=True)

    # Panel kiri: Jumlah sampel absolut
    sns.heatmap(
        cm_counts,
        annot=True,
        fmt="d",
        cmap=cmap_green,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        linewidths=0.6,
        linecolor="#FFFFFF",
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Jumlah Sampel TEST)", fontsize=12, fontweight="bold", pad=12)
    axes[0].set_xlabel("Prediksi Model")
    axes[0].set_ylabel("Label Aktual")

    # Panel kanan: Persentase per kelas aktual (Recall diagonal)
    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".1f",
        cmap=cmap_green,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        vmin=0,
        vmax=100,
        linewidths=0.6,
        linecolor="#FFFFFF",
        annot_kws={"size": 10},
        cbar_kws={"label": "Persentase (%)"},
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix Ternormalisasi (%)", fontsize=12, fontweight="bold", pad=12)
    axes[1].set_xlabel("Prediksi Model")
    axes[1].set_ylabel("Label Aktual")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_metrics(per_class: dict, class_names: list[str], out_path: Path):
    x = np.arange(len(class_names))
    w = 0.25

    prec = [per_class[c]["precision"] for c in class_names]
    rec = [per_class[c]["recall"] for c in class_names]
    f1 = [per_class[c]["f1_score"] for c in class_names]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar(x - w, prec, width=w, label="Precision", color=PALETTE_PRIMARY)
    b2 = ax.bar(x, rec, width=w, label="Recall", color=PALETTE_SECONDARY)
    b3 = ax.bar(x + w, f1, width=w, label="F1-Score", color=PALETTE_ACCENT)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.014,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=PALETTE_TEXT,
            )

    ax.set_title("Evaluasi Precision, Recall, dan F1-Score per Kelas (TEST)", fontsize=12.5, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={per_class[c]['support']})" for c in class_names])
    ax.set_ylabel("Skor (0.00 - 1.00)")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID, ncol=3, loc="upper center")

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_tuning(
    ablation_results: list[dict],
    grid_results: list[dict],
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    # Panel kiri: Ablation Study (Linear vs RBF per mode fitur)
    if ablation_results:
        modes = ["hog_only", "color_only", "hog_color"]
        mode_labels = ["HOG Only\n(3780)", "Color Only\n(130)", "HOG + Color\n(3910)"]
        present_modes = []
        present_labels = []
        lin_scores = []
        rbf_scores = []

        for m, lbl in zip(modes, mode_labels):
            sub = [r for r in ablation_results if r.get("mode") == m]
            if not sub:
                continue
            present_modes.append(m)
            present_labels.append(lbl)
            lin_val = next((r["valid_f1_macro"] for r in sub if r.get("kernel") == "linear"), 0.0)
            rbf_val = next((r["valid_f1_macro"] for r in sub if r.get("kernel") == "rbf"), 0.0)
            lin_scores.append(lin_val)
            rbf_scores.append(rbf_val)

        x = np.arange(len(present_modes))
        w = 0.34
        bl = axes[0].bar(x - w / 2, lin_scores, width=w, label="Linear SVM", color=PALETTE_ACCENT)
        br = axes[0].bar(x + w / 2, rbf_scores, width=w, label="RBF SVM", color=PALETTE_PRIMARY)
        for bars in (bl, br):
            for bar in bars:
                v = bar.get_height()
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2, v + 0.012,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=PALETTE_TEXT
                )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(present_labels)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("F1-Macro (VALID)")
        axes[0].set_title("Ablation Study: Jenis Fitur vs Kernel", fontsize=12, fontweight="bold", pad=12)
        axes[0].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID)
    else:
        axes[0].text(0.5, 0.5, "Data ablation tidak tersedia", ha="center", va="center")
        axes[0].axis("off")

    # Panel kanan: GridSearchCV Train vs CV F1-Macro (cek overfitting)
    if grid_results:
        top_g = sorted(grid_results, key=lambda r: r["rank"])[:8]
        labels = []
        train_f1 = []
        cv_f1 = []
        cv_std = []

        for item in top_g:
            p = item["params"]
            kern = p.get("svm__kernel", "?")
            c_val = p.get("svm__C", "?")
            gam = p.get("svm__gamma", None)
            if kern == "rbf" and gam is not None:
                gam_str = str(gam) if isinstance(gam, str) else f"{float(gam):.1e}"
                lbl = f"RBF C={c_val}\ng={gam_str}"
            else:
                lbl = f"{kern.upper()} C={c_val}"
            labels.append(lbl)
            train_f1.append(item["mean_train_f1_macro"])
            cv_f1.append(item["mean_cv_f1_macro"])
            cv_std.append(item["std_cv_f1_macro"])

        y_pos = np.arange(len(labels))[::-1]
        h = 0.36
        axes[1].barh(y_pos + h / 2, train_f1, height=h, label="Mean Train F1-Macro", color=PALETTE_ACCENT)
        axes[1].barh(
            y_pos - h / 2, cv_f1, height=h, xerr=cv_std,
            label="Mean CV F1-Macro (+/- std)", color=PALETTE_PRIMARY,
            error_kw={"ecolor": PALETTE_TEXT, "elinewidth": 1.0, "capsize": 2.5},
        )
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels, fontsize=8.5)
        axes[1].set_xlim(0.0, 1.08)
        axes[1].set_xlabel("F1-Macro")
        axes[1].set_title("Top GridSearchCV: Train vs CV (Cek Overfitting)", fontsize=12, fontweight="bold", pad=12)
        axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID, loc="lower right")
    else:
        axes[1].text(0.5, 0.5, "Data GridSearchCV tidak tersedia", ha="center", va="center")
        axes[1].axis("off")

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_onehot: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> tuple[dict, float]:
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    auc_per_class = {}

    for i, cname in enumerate(class_names):
        if len(np.unique(y_onehot[:, i])) < 2:
            auc_per_class[cname] = 0.0
            continue
        fpr, tpr, _ = roc_curve(y_onehot[:, i], y_proba[:, i])
        roc_auc = float(auc(fpr, tpr))
        auc_per_class[cname] = round(roc_auc, 4)
        ax.plot(
            fpr, tpr,
            color=CLASS_COLORS[i % len(CLASS_COLORS)],
            linewidth=2.0,
            label=f"{cname} (AUC = {roc_auc:.3f})",
        )

    macro_auc = float(roc_auc_score(y_onehot, y_proba, multi_class="ovr", average="macro"))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", linewidth=1.2, label="Acak (AUC = 0.500)")

    ax.set_title(
        f"Kurva ROC One-vs-Rest (Probabilitas Terkalibrasi, Macro AUC = {macro_auc:.3f})",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=PALETTE_GRID, loc="lower right")

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return auc_per_class, round(macro_auc, 4)


def plot_error_analysis(
    y_test: np.ndarray,
    y_pred_raw: np.ndarray,
    y_proba: np.ndarray,
    paths_test: np.ndarray,
    class_names: list[str],
    out_path: Path,
    max_samples: int = 5,
):
    mis_idx = np.where(y_test != y_pred_raw)[0]
    if len(mis_idx) == 0:
        return

    # Prioritaskan variasi pasangan kesalahan yang berbeda terlebih dahulu
    selected = []
    seen_pairs = set()
    for idx in mis_idx:
        pair = (int(y_test[idx]), int(y_pred_raw[idx]))
        if pair not in seen_pairs and Path(str(paths_test[idx])).exists():
            selected.append(int(idx))
            seen_pairs.add(pair)
        if len(selected) >= max_samples:
            break

    if len(selected) < max_samples:
        for idx in mis_idx:
            idx_i = int(idx)
            if idx_i not in selected and Path(str(paths_test[idx_i])).exists():
                selected.append(idx_i)
            if len(selected) >= max_samples:
                break

    if not selected:
        return

    fig, axes = plt.subplots(1, len(selected), figsize=(2.75 * len(selected), 3.6))
    if len(selected) == 1:
        axes = [axes]

    for ax, idx in zip(axes, selected):
        img_path = Path(str(paths_test[idx]))
        true_cls = class_names[int(y_test[idx])]
        pred_cls = class_names[int(y_pred_raw[idx])]
        p_pred = float(y_proba[idx, int(y_pred_raw[idx])]) * 100.0
        p_true = float(y_proba[idx, int(y_test[idx])]) * 100.0

        try:
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB"))
        except (UnidentifiedImageError, OSError):
            ax.text(0.5, 0.5, "Gambar gagal\ndibaca", ha="center", va="center")

        ax.set_title(
            f"Aktual: {true_cls}\nPrediksi: {pred_cls}\nEst. P({pred_cls}): {p_pred:.1f}%\nEst. P({true_cls}): {p_true:.1f}%",
            fontsize=8.5,
            color=PALETTE_TEXT,
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#C8553D")
            spine.set_linewidth(1.1)

    fig.suptitle("Contoh Sampel TEST yang Salah Klasifikasi (Analisis Error)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 70)
    print("EVALUASI AKHIR MODEL SVM PADA DATA TEST - PALMORA AI")
    print("=" * 70)

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model tidak ditemukan di {MODEL_PATH}. Jalankan dulu: python src/train.py")
        return
    if not CACHE_PATH.exists():
        print(f"[ERROR] Cache fitur tidak ditemukan di {CACHE_PATH}. Jalankan dulu: python src/train.py")
        return

    EVAL_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    print(f"\n1. Memuat model dari {MODEL_PATH.as_posix()}...")
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    calibrated_model = artifact["calibrated_model"]
    class_names = list(artifact["class_names"])
    feature_mode = str(artifact["feature_mode"])
    hog_dim = int(artifact["hog_dim"])
    n_classes = len(class_names)

    cached = np.load(CACHE_PATH, allow_pickle=False)
    X_test_full = cached["X_test"]
    y_test = cached["y_test"].astype(np.int32)
    paths_test = cached["paths_test"]
    X_test = slice_features(X_test_full, feature_mode, hog_dim)

    print(f"   Mode fitur          : {feature_mode} ({X_test.shape[1]} fitur)")
    print(f"   Parameter terbaik   : {artifact['best_params']}")
    print(f"   Jumlah sampel TEST  : {len(y_test)} (tidak pernah dipakai saat training/tuning)")

    # Statistik internal Support Vector (menjelaskan kapasitas & ukuran file model)
    svm_step = pipeline.named_steps.get("svm")
    sv_info = {}
    if svm_step is not None and hasattr(svm_step, "n_support_"):
        n_sv_per_class = {
            cname: int(cnt) for cname, cnt in zip(class_names, svm_step.n_support_)
        }
        total_sv = int(np.sum(svm_step.n_support_))
        train_n = int(artifact["dataset_splits"]["train"])
        sv_ratio = round(total_sv / train_n * 100.0, 2) if train_n > 0 else 0.0
        sv_info = {
            "total_support_vectors": total_sv,
            "train_samples": train_n,
            "support_vector_ratio_pct": sv_ratio,
            "per_class": n_sv_per_class,
        }
        print(f"   Support Vectors     : {total_sv} / {train_n} sampel train ({sv_ratio:.1f}%)")
        print(f"     Per kelas         : {n_sv_per_class}")

    # Tampilkan kembali ringkasan Ablation & GridSearchCV dari artifact
    print("\n2. RINGKASAN ABLATION STUDY (VALID - dari training):")
    for r in artifact.get("ablation_results", []):
        print(
            f"   [{r['mode']:<10} | {r['n_features']:>4} fitur | {r['kernel']:<6}] "
            f"Acc={r['valid_accuracy']:.4f} | F1-Macro={r['valid_f1_macro']:.4f} | "
            f"F1-Weighted={r['valid_f1_weighted']:.4f}"
        )

    print("\n3. TOP 5 KOMBINASI GridSearchCV (CV StratifiedGroupKFold):")
    top5 = sorted(artifact.get("grid_results", []), key=lambda x: x["rank"])[:5]
    for item in top5:
        p = item["params"]
        print(
            f"   Rank {item['rank']}: kernel={p.get('svm__kernel')}, C={p.get('svm__C')}, "
            f"gamma={p.get('svm__gamma', '-')} | Train F1={item['mean_train_f1_macro']:.4f} | "
            f"CV F1={item['mean_cv_f1_macro']:.4f} (+/- {item['std_cv_f1_macro']:.4f})"
        )

    # 4. Prediksi & evaluasi utama pada TEST (Raw SVM Pipeline)
    print("\n" + "=" * 70)
    print("4. HASIL EVALUASI UTAMA PADA DATA TEST (RAW SVM PIPELINE)")
    print("=" * 70)
    y_pred_raw = pipeline.predict(X_test).astype(np.int32)

    acc_raw = float(accuracy_score(y_test, y_pred_raw))
    prec_mac = float(precision_score(y_test, y_pred_raw, average="macro", zero_division=0))
    rec_mac = float(recall_score(y_test, y_pred_raw, average="macro", zero_division=0))
    f1_mac = float(f1_score(y_test, y_pred_raw, average="macro", zero_division=0))
    prec_wt = float(precision_score(y_test, y_pred_raw, average="weighted", zero_division=0))
    rec_wt = float(recall_score(y_test, y_pred_raw, average="weighted", zero_division=0))
    f1_wt = float(f1_score(y_test, y_pred_raw, average="weighted", zero_division=0))

    print(f"   Accuracy            : {acc_raw:.4f} ({acc_raw * 100:.2f}%)")
    print(f"   Precision (Macro)   : {prec_mac:.4f}   | Weighted: {prec_wt:.4f}")
    print(f"   Recall    (Macro)   : {rec_mac:.4f}   | Weighted: {rec_wt:.4f}")
    print(f"   F1-Score  (Macro)   : {f1_mac:.4f}   | Weighted: {f1_wt:.4f}")

    report_text = classification_report(
        y_test, y_pred_raw, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred_raw, target_names=class_names, digits=4, output_dict=True, zero_division=0
    )
    print("\n   Classification Report (TEST):")
    for line in report_text.splitlines():
        print(f"   {line}")

    per_class_metrics = {}
    for cname in class_names:
        rc = report_dict[cname]
        per_class_metrics[cname] = {
            "precision": round(float(rc["precision"]), 4),
            "recall": round(float(rc["recall"]), 4),
            "f1_score": round(float(rc["f1-score"]), 4),
            "support": int(rc["support"]),
        }

    # Confusion Matrix
    cm_counts = confusion_matrix(y_test, y_pred_raw, labels=list(range(n_classes)))
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = cm_counts / np.where(row_sums == 0, 1, row_sums)

    # Pasangan kesalahan terbesar
    mis_pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm_counts[i, j] > 0:
                pct = float(cm_norm[i, j] * 100.0)
                mis_pairs.append({
                    "true_label": class_names[i],
                    "predicted_label": class_names[j],
                    "count": int(cm_counts[i, j]),
                    "pct_of_true_class": round(pct, 2),
                })
    mis_pairs.sort(key=lambda d: d["count"], reverse=True)

    print("\n   5 Pasangan Salah Klasifikasi Terbanyak:")
    for mp in mis_pairs[:5]:
        print(
            f"     - {mp['true_label']:<8} -> salah ditebak {mp['predicted_label']:<8} : "
            f"{mp['count']:>3} sampel ({mp['pct_of_true_class']:.1f}% dari aktual {mp['true_label']})"
        )

    # 5. Evaluasi Probabilitas Terkalibrasi pada TEST
    print("\n" + "=" * 70)
    print("5. EVALUASI PROBABILITAS TERKALIBRASI (PLATT SCALING) PADA TEST")
    print("=" * 70)
    y_proba = calibrated_model.predict_proba(X_test)
    y_pred_cal = np.argmax(y_proba, axis=1).astype(np.int32)
    y_onehot = label_binarize(y_test, classes=list(range(n_classes)))

    cal_acc = float(accuracy_score(y_test, y_pred_cal))
    cal_f1_mac = float(f1_score(y_test, y_pred_cal, average="macro", zero_division=0))
    cal_f1_wt = float(f1_score(y_test, y_pred_cal, average="weighted", zero_division=0))
    cal_logloss = float(log_loss(y_test, y_proba, labels=list(range(n_classes))))
    cal_brier = multiclass_brier_score(y_onehot, y_proba)
    agreement = float(np.mean(y_pred_raw == y_pred_cal))

    print(f"   Calibrated Accuracy   : {cal_acc:.4f} | F1-Macro: {cal_f1_mac:.4f}")
    print(f"   Multi-class Log Loss  : {cal_logloss:.4f} (acak 5 kelas = {np.log(n_classes):.3f})")
    print(f"   Multi-class Brier     : {cal_brier:.4f} (lebih rendah = lebih baik)")
    print(f"   Kesepakatan Raw vs Cal: {agreement * 100:.2f}% ({int(np.sum(y_pred_raw == y_pred_cal))}/{len(y_test)} sampel)")

    # Perbandingan generalisasi VALID vs TEST
    val_m = artifact.get("valid_metrics", {})
    val_acc = float(val_m.get("accuracy", 0.0))
    val_f1m = float(val_m.get("f1_macro", 0.0))
    print("\n   Perbandingan Generalisasi (VALID vs TEST):")
    print(f"     - Accuracy : VALID={val_acc:.4f} | TEST={acc_raw:.4f} | selisih={acc_raw - val_acc:+.4f}")
    print(f"     - F1-Macro : VALID={val_f1m:.4f} | TEST={f1_mac:.4f} | selisih={f1_mac - val_f1m:+.4f}")

    # 6. Simpan seluruh grafik evaluasi
    cm_plot_path = EVAL_PLOT_DIR / "confusion_matrix.png"
    pc_plot_path = EVAL_PLOT_DIR / "per_class_metrics.png"
    ab_plot_path = EVAL_PLOT_DIR / "ablation_and_tuning.png"
    roc_plot_path = EVAL_PLOT_DIR / "roc_curves.png"
    err_plot_path = EVAL_PLOT_DIR / "error_analysis.png"

    plot_confusion_matrices(cm_counts, cm_norm, class_names, cm_plot_path)
    plot_per_class_metrics(per_class_metrics, class_names, pc_plot_path)
    plot_ablation_and_tuning(
        artifact.get("ablation_results", []),
        artifact.get("grid_results", []),
        ab_plot_path,
    )
    auc_per_class, macro_auc = plot_roc_curves(y_onehot, y_proba, class_names, roc_plot_path)
    plot_error_analysis(y_test, y_pred_raw, y_proba, paths_test, class_names, err_plot_path)

    print(f"   ROC-AUC Macro (OvR)   : {macro_auc:.4f}")
    print(f"   ROC-AUC per kelas     : {auc_per_class}")

    # 7. Simpan seluruh hasil aktual ke JSON untuk aplikasi Streamlit & laporan
    saved_plots = [p.as_posix() for p in sorted(EVAL_PLOT_DIR.glob("*.png"))]
    eval_results = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model_path": MODEL_PATH.as_posix(),
        "test_samples": int(len(y_test)),
        "class_names": class_names,
        "feature_mode": feature_mode,
        "feature_dim": int(X_test.shape[1]),
        "best_kernel": str(artifact.get("best_kernel", "unknown")),
        "best_params": artifact.get("best_params", {}),
        "calibration_method": artifact.get("calibration_method", ""),
        "support_vectors": sv_info,
        "raw_svm_test_metrics": {
            "accuracy": round(acc_raw, 4),
            "precision_macro": round(prec_mac, 4),
            "recall_macro": round(rec_mac, 4),
            "f1_macro": round(f1_mac, 4),
            "precision_weighted": round(prec_wt, 4),
            "recall_weighted": round(rec_wt, 4),
            "f1_weighted": round(f1_wt, 4),
        },
        "calibrated_test_metrics": {
            "accuracy": round(cal_acc, 4),
            "f1_macro": round(cal_f1_mac, 4),
            "f1_weighted": round(cal_f1_wt, 4),
            "log_loss": round(cal_logloss, 4),
            "multiclass_brier": round(cal_brier, 4),
            "roc_auc_ovr_macro": macro_auc,
            "roc_auc_per_class": auc_per_class,
        },
        "decision_agreement_raw_vs_calibrated": round(agreement, 4),
        "valid_vs_test_comparison": {
            "valid_accuracy": round(val_acc, 4),
            "test_accuracy": round(acc_raw, 4),
            "accuracy_diff": round(acc_raw - val_acc, 4),
            "valid_f1_macro": round(val_f1m, 4),
            "test_f1_macro": round(f1_mac, 4),
            "f1_macro_diff": round(f1_mac - val_f1m, 4),
            "valid_log_loss": round(float(val_m.get("calibrated_log_loss", 0.0)), 4),
            "test_log_loss": round(cal_logloss, 4),
        },
        "per_class_metrics": per_class_metrics,
        "classification_report_text": report_text,
        "confusion_matrix_counts": cm_counts.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "top_misclassifications": mis_pairs[:10],
        "ablation_results": artifact.get("ablation_results", []),
        "grid_results_top": sorted(artifact.get("grid_results", []), key=lambda x: x["rank"])[:10],
        "dataset_splits": artifact.get("dataset_splits", {}),
        "saved_plots": saved_plots,
    }

    with open(EVAL_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("EVALUASI SELESAI & ARTEFAK BERHASIL DISIMPAN")
    print("=" * 70)
    print(f"   Ringkasan metrik JSON : {EVAL_JSON_PATH.as_posix()}")
    print("   Grafik evaluasi tersimpan:")
    for p in saved_plots:
        print(f"     - {p}")


if __name__ == "__main__":
    main()