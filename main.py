"""
main.py
-------
Runs the self-pruning neural network experiment on CIFAR-10.

Workflow:
  1. Load CIFAR-10 (train / test).
  2. For each lambda value in [1e-5, 1e-4, 1e-3]:
       a. Build a fresh SelfPruningNet.
       b. Train for `NUM_EPOCHS` epochs.
          Total loss = CrossEntropyLoss + lambda * SparsityLoss
       c. Evaluate test accuracy and sparsity level.
  3. Print a results table.
  4. Plot the gate-value histogram for the model with the best accuracy.
     Save as gates.png.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt

from model import SelfPruningNet
from utils import sparsity_loss, compute_accuracy, get_all_gate_values, compute_sparsity

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
NUM_EPOCHS   = 3          # keep training short; tweak if needed
BATCH_SIZE   = 256
LR           = 1e-3
LAMBDAS      = [1e-5, 1e-4, 1e-3]   # sparsity penalty strengths

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_loaders():
    """Download CIFAR-10 and return (train_loader, test_loader)."""

    # Standard CIFAR-10 normalisation
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_transform)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, lam):
    """
    Train for one epoch.

    Returns (avg_ce_loss, avg_sparsity_loss, avg_total_loss).
    """
    model.train()
    total_ce   = 0.0
    total_sp   = 0.0
    total_loss = 0.0
    n_batches  = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        logits  = model(images)
        ce_loss = criterion(logits, labels)
        sp_loss = sparsity_loss(model)

        loss = ce_loss + lam * sp_loss
        loss.backward()

        # Gradient clipping – prevents occasional large updates
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        total_ce   += ce_loss.item()
        total_sp   += sp_loss.item()
        total_loss += loss.item()
        n_batches  += 1

    return total_ce / n_batches, total_sp / n_batches, total_loss / n_batches


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------

def run_experiment(train_loader, test_loader, lam: float):
    """Train a fresh model with a given lambda and return results dict."""

    print(f"{'='*60}")
    print(f"  λ = {lam:.0e}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, NUM_EPOCHS + 1):
        ce, sp, total = train_one_epoch(model, train_loader, optimizer, criterion, lam)
        print(f"  Epoch {epoch}/{NUM_EPOCHS}  |  "
              f"CE: {ce:.4f}  Sparsity: {sp:.1f}  Total: {total:.4f}")

    accuracy = compute_accuracy(model, test_loader, device)
    sparsity = compute_sparsity(model)

    print(f"  → Test accuracy : {accuracy*100:.2f}%")
    print(f"  → Sparsity level: {sparsity*100:.2f}% of gates < 1e-2\n")

    return {
        "lambda"   : lam,
        "accuracy" : accuracy,
        "sparsity" : sparsity,
        "model"    : model,
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_gate_histogram(model, lam: float, save_path: str = "gates.png"):
    """Plot a histogram of all gate values for the given model."""

    gates = get_all_gate_values(model).numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates, bins=80, color="#2563EB", edgecolor="none", alpha=0.85)

    ax.axvline(x=0.01, color="#DC2626", linestyle="--", linewidth=1.5,
               label="Prune threshold (0.01)")

    pruned_pct = (gates < 0.01).mean() * 100
    ax.set_title(
        f"Gate Value Distribution  (λ = {lam:.0e})\n"
        f"{pruned_pct:.1f}% of gates below prune threshold",
        fontsize=13, pad=12
    )
    ax.set_xlabel("Gate value  [sigmoid(gate_score)]", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Gate histogram saved → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    train_loader, test_loader = get_loaders()

    results = []
    for lam in LAMBDAS:
        result = run_experiment(train_loader, test_loader, lam)
        results.append(result)

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------
    print("\n" + "="*55)
    print(f"  {'λ':<12} {'Accuracy':>12} {'Sparsity':>14}")
    print("-"*55)
    for r in results:
        print(f"  {r['lambda']:<12.0e} "
              f"{r['accuracy']*100:>10.2f}%  "
              f"{r['sparsity']*100:>12.2f}%")
    print("="*55)

    # ------------------------------------------------------------------
    # Visualise gates for the best-accuracy model
    # ------------------------------------------------------------------
    best = max(results, key=lambda r: r["accuracy"])
    print(f"\nPlotting gates for best model (λ = {best['lambda']:.0e}) …")
    plot_gate_histogram(best["model"], best["lambda"], save_path="gates.png")

    print("\nDone!")


if __name__ == "__main__":
    main()
