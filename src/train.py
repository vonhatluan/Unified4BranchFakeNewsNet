"""Training entrypoint for Unified4BranchFakeNewsNet."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from src.config import CKPT_DIR, DATA_DIR, HF_CFG_DIR, ensure_work_dirs
from src.dataset import Unified8DatasetLoader, UnifiedCollator
from src.models import Unified4BranchFakeNewsNet, compute_multitask_loss


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


@torch.no_grad()
def evaluate_on_val(model: Unified4BranchFakeNewsNet, loader: DataLoader, device: torch.device):
    model.eval()
    preds_all, labels_all, val_loss_sum = [], [], 0.0
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc="Validation", leave=False):
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(device.type, enabled=use_amp):
            outputs = model(batch)
            loss = compute_multitask_loss(outputs, batch["labels"], batch["modality_mask"])
        val_loss_sum += loss.item()
        preds_all.extend(torch.argmax(outputs["fused_logits"], dim=-1).cpu().numpy())
        labels_all.extend(batch["labels"].cpu().numpy())
    return (
        val_loss_sum / max(len(loader), 1),
        accuracy_score(labels_all, preds_all),
        f1_score(labels_all, preds_all, average="macro"),
    )


def train(
    data_dir: Path = DATA_DIR,
    ckpt_dir: Path = CKPT_DIR,
    hf_cfg_dir: Path = HF_CFG_DIR,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    epochs: int = 3,
    steps_per_epoch: int = 1200,
    lr: float = 3e-5,
    force_retrain: bool = False,
) -> None:
    ensure_work_dirs()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_model_path = ckpt_dir / "best_unified_4expert.pt"
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pt"

    has_weights = best_model_path.exists() and best_model_path.stat().st_size > 100 * 1024 * 1024
    model = Unified4BranchFakeNewsNet(
        hidden_dim=256, hf_cfg_dir=hf_cfg_dir, from_config_only=has_weights and not force_retrain
    ).float().to(device)

    if not force_retrain and has_weights:
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()
        print(f"Best weights already exist at {best_model_path}. Use --force to retrain.")
        return

    train_dataset = Unified8DatasetLoader(data_dir / "unified_train.jsonl")
    val_dataset = Unified8DatasetLoader(data_dir / "unified_val.jsonl", max_samples=4000)

    source_list = [s["dataset_source"] for s in train_dataset.samples]
    unique_srcs, src_counts = np.unique(source_list, return_counts=True)
    src_weight_map = {src: 1.0 / (cnt ** 0.65) for src, cnt in zip(unique_srcs, src_counts)}
    sample_weights = [src_weight_map[src] for src in source_list]

    collator = UnifiedCollator(hf_cfg_dir=hf_cfg_dir)
    balanced_sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=steps_per_epoch * batch_size, replacement=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=balanced_sampler,
        collate_fn=collator,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max((epochs * steps_per_epoch) // grad_accum_steps, 1)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_val_f1 = 0, 0.0
    if latest_ckpt_path.exists():
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1 if ckpt.get("epoch_done", False) else ckpt["epoch"]
        best_val_f1 = ckpt.get("best_val_f1", 0.0)

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch + 1}/{epochs}")
        for step, batch in pbar:
            batch = move_batch_to_device(batch, device)
            with torch.amp.autocast(device.type, enabled=use_amp):
                outputs = model(batch)
                loss = compute_multitask_loss(outputs, batch["labels"], batch["modality_mask"])
            scaler.scale(loss / grad_accum_steps).backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if (step + 1) % 400 == 0:
                torch.save({
                    "epoch": epoch,
                    "epoch_done": False,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_f1": best_val_f1,
                }, latest_ckpt_path)

        _, val_acc, val_f1 = evaluate_on_val(model, val_loader, device)
        print(f"EPOCH {epoch + 1}/{epochs}: Val Acc = {val_acc * 100:.2f}% | Val Macro-F1 = {val_f1:.4f}")
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model to {best_model_path}")

        torch.save({
            "epoch": epoch,
            "epoch_done": True,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_f1": best_val_f1,
        }, latest_ckpt_path)

    if latest_ckpt_path.exists():
        latest_ckpt_path.unlink()
    print("Training complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Unified4BranchFakeNewsNet.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--hf-cfg-dir", type=Path, default=HF_CFG_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        hf_cfg_dir=args.hf_cfg_dir,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        force_retrain=args.force,
    )


if __name__ == "__main__":
    main()
