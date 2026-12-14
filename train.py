"""CLI entry point to train and evaluate the CIFAR-10 CNN classifier."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from src.config import CIFAR10_CLASSES, TrainConfig
from src.data import create_dataloaders
from src.evaluate import evaluate_and_save_artifacts
from src.model import ImageClassifierCNN
from src.trainer import train_model


def set_seed(seed: int) -> None:
    """Ensure reproducible random number generation across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train and evaluate a from-scratch CNN on CIFAR-10."
    )
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--min-epochs", type=int, default=defaults.min_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        min_epochs=args.min_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
        seed=args.seed,
    )

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=cfg.data_dir,
        batch_size=cfg.batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(
        f"Dataset splits -> Train: {len(train_loader.dataset)}, "
        f"Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}"
    )

    model = ImageClassifierCNN(
        num_classes=len(CIFAR10_CLASSES),
        in_channels=3,
        input_size=32,
        conv_channels=cfg.conv_channels,
        dropout_fc=cfg.dropout_fc,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model architecture:\n{model}\nTotal trainable parameters: {total_params:,}\n")

    checkpoint_path = cfg.output_dir / "best_model.pt"
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=cfg.epochs,
        min_epochs=cfg.min_epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        patience=cfg.patience,
        min_delta=cfg.min_delta,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    evaluate_and_save_artifacts(
        model=model,
        test_loader=test_loader,
        history=history,
        class_names=CIFAR10_CLASSES,
        output_dir=cfg.output_dir,
        device=device,
    )
    print(f"\nSaved checkpoints, metrics, and plots to: {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()
