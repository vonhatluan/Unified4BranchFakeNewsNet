"""Test set evaluation and visualization generator for Unified4BranchFakeNewsNet."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import CKPT_DIR, DATA_DIR, EVAL_DIR, HF_CFG_DIR
from src.dataset import Unified8DatasetLoader, UnifiedCollator
from src.models import Unified4BranchFakeNewsNet


@torch.no_grad()
def evaluate(
    data_dir: Path = DATA_DIR,
    ckpt_dir: Path = CKPT_DIR,
    eval_dir: Path = EVAL_DIR,
    hf_cfg_dir: Path = HF_CFG_DIR,
    max_samples: int = 8000,
    batch_size: int = 32,
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_model_path = ckpt_dir / "best_unified_4expert.pt"
    if not best_model_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found at {best_model_path}")

    model = Unified4BranchFakeNewsNet(
        hidden_dim=256, hf_cfg_dir=hf_cfg_dir, from_config_only=True
    ).float().to(device)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    collator = UnifiedCollator(hf_cfg_dir=hf_cfg_dir)
    test_dataset = Unified8DatasetLoader(data_dir / "unified_test.jsonl", max_samples=max_samples)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    all_labels, all_preds, all_fake_probs, all_sources, all_attn_weights = [], [], [], [], []
    use_amp = device.type == "cuda"
    for batch in tqdm(test_loader, desc="Evaluating Test Set"):
        batch_dev = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        with torch.amp.autocast(device.type, enabled=use_amp):
            outputs = model(batch_dev)
        probs = torch.softmax(outputs["fused_logits"].float(), dim=-1)
        all_labels.extend(batch["labels"].numpy())
        all_preds.extend(torch.argmax(probs, dim=-1).cpu().numpy())
        all_fake_probs.extend(probs[:, 1].cpu().numpy())
        all_sources.extend(batch["sources"])
        all_attn_weights.extend(outputs["attn_weights"].float().cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_fake_probs)
    attn_mat = np.array(all_attn_weights)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    df_eval = pd.DataFrame({
        "source": all_sources,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    })
    per_ds_rows = []
    for src_name, grp in df_eval.groupby("source"):
        acc_s = accuracy_score(grp["y_true"], grp["y_pred"])
        f1_s = f1_score(grp["y_true"], grp["y_pred"], average="macro", zero_division=0)
        try:
            fpr_s, tpr_s, _ = roc_curve(grp["y_true"], grp["y_prob"])
            auc_s = auc(fpr_s, tpr_s)
        except Exception:
            auc_s = 0.5
        per_ds_rows.append({
            "Bộ dữ liệu": src_name,
            "Số mẫu Test": len(grp),
            "Accuracy (%)": round(acc_s * 100, 2),
            "Macro-F1": round(f1_s, 4),
            "ROC-AUC": round(auc_s, 4),
        })

    df_per_ds = pd.DataFrame(per_ds_rows)
    csv_path = eval_dir / "test_metrics_by_dataset.csv"
    df_per_ds.to_csv(csv_path, index=False)
    print(df_per_ds.to_string(index=False))

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(18, 13))

    ax1 = plt.subplot(2, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot_labels = np.array([
        [f"{cm[0, 0]:,}\n({cm_pct[0, 0]:.1f}%)", f"{cm[0, 1]:,}\n({cm_pct[0, 1]:.1f}%)"],
        [f"{cm[1, 0]:,}\n({cm_pct[1, 0]:.1f}%)", f"{cm[1, 1]:,}\n({cm_pct[1, 1]:.1f}%)"],
    ])
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        ax=ax1,
        xticklabels=["Dự đoán: Tin Thật (0)", "Dự đoán: Tin Giả (1)"],
        yticklabels=["Thực tế: Tin Thật (0)", "Thực tế: Tin Giả (1)"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax1.set_title("1. Ma trận Nhầm lẫn (Confusion Matrix)", fontsize=13, fontweight="bold")

    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(fpr, tpr, color="#2563eb", lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax2.plot(rec_curve, prec_curve, color="#16a34a", lw=2.2, linestyle="-.", label=f"PR Curve (AP = {pr_auc:.4f})")
    ax2.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--")
    ax2.set_title("2. Đường cong Đánh giá Ngưỡng ROC & PR", fontsize=13, fontweight="bold")
    ax2.legend(loc="lower right")

    ax3 = plt.subplot(2, 2, 3)
    x_idx = np.arange(len(df_per_ds))
    ax3.bar(x_idx - 0.18, df_per_ds["Accuracy (%)"] / 100.0, width=0.36, label="Accuracy", color="#3b82f6")
    ax3.bar(x_idx + 0.18, df_per_ds["Macro-F1"], width=0.36, label="Macro F1-Score", color="#f59e0b")
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(df_per_ds["Bộ dữ liệu"], rotation=25, ha="right", fontsize=9.5)
    ax3.set_ylim([0, 1.12])
    ax3.set_title("3. Biểu đồ Cột So sánh Accuracy & Macro-F1", fontsize=13, fontweight="bold")
    ax3.legend(loc="upper right")

    ax4 = plt.subplot(2, 2, 4)
    x_grid = np.linspace(0, 1, 300)
    for vals, col, lbl in [
        (y_prob[y_true == 0], "#0ea5e9", "Tin Thật (0)"),
        (y_prob[y_true == 1], "#ef4444", "Tin Giả (1)"),
    ]:
        if len(vals) > 5 and np.std(vals) > 1e-4:
            yw = gaussian_kde(vals, bw_method=0.15)(x_grid)
            ax4.plot(x_grid, yw, color=col, lw=2.5, label=lbl)
            ax4.fill_between(x_grid, yw, color=col, alpha=0.25)
    ax4.axvline(0.5, color="#334155", linestyle="--")
    ax4.set_title("4. Phân tách Mật độ Xác suất Real vs. Fake", fontsize=13, fontweight="bold")
    ax4.legend(loc="upper center")

    plt.tight_layout(pad=2.5)
    plt.savefig(eval_dir / "evaluation_dashboard_4charts.png", dpi=300, bbox_inches="tight")
    plt.close()

    _, ax_wave = plt.subplots(figsize=(16, 4.2))
    n_show = min(150, len(attn_mat))
    for k, (ename, col) in enumerate(
        zip(
            ["1. Content", "2. Multimodal", "3. Evidence RAG", "4. Propagation"],
            ["#3b82f6", "#8b5cf6", "#10b981", "#f97316"],
        )
    ):
        ax_wave.plot(np.arange(n_show), attn_mat[:n_show, k], label=ename, color=col, lw=1.8)
    ax_wave.set_title("Sóng Biến thiên Trọng số Attention của 4 Chuyên gia", fontsize=12, fontweight="bold")
    ax_wave.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(eval_dir / "attention_weights_waveform.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Unified4BranchFakeNewsNet on test split.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--hf-cfg-dir", type=Path, default=HF_CFG_DIR)
    parser.add_argument("--max-samples", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        eval_dir=args.eval_dir,
        hf_cfg_dir=args.hf_cfg_dir,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
