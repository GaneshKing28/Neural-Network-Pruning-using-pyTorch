# Self-Pruning Neural Network

A clean PyTorch implementation of a neural network that **learns to prune its own weights** during training using differentiable gate scores.

---

## Concept: What Is Self-Pruning?

Traditional neural network pruning is a two-step process: train the network fully, then remove unimportant weights based on some heuristic (e.g. magnitude). This project implements a **differentiable, end-to-end** alternative where pruning happens *during* training.

Each weight in the network has a corresponding **gate score** `g_ij`. Before the forward pass, the gate score is passed through a sigmoid to produce a gate value in `(0, 1)`:

```
gate_ij = sigmoid(gate_score_ij)
pruned_weight_ij = weight_ij × gate_ij
```

When `gate_ij → 0`, the weight is effectively zeroed out ("pruned"). The network learns *which* weights to prune by jointly optimising for task performance and sparsity.

---

## Why Does L1 Loss Encourage Sparsity?

The sparsity loss is the **L1 norm** of all gate values:

```
L_sparsity = Σ |gate_ij|   (gate values are already in (0,1), so this is just their sum)
```

**L1 vs L2 — the key difference:**

| Regulariser | Gradient w.r.t. gate | Effect |
|-------------|----------------------|--------|
| L2 (ridge)  | `2 × gate`           | Shrinks large gates strongly, barely touches small ones |
| L1 (lasso)  | `sign(gate)` = constant | Applies the **same** pull towards zero for every gate, regardless of its size |

Because L1 applies a constant gradient (rather than a proportional one), it drives many gates all the way to zero rather than just making them smaller. This "sparse solution" property of L1 regularisation is well-studied in statistics (LASSO regression) and neural network pruning.

The total training loss balances task performance against sparsity:

```
L_total = CrossEntropyLoss + λ × L_sparsity
```

A larger `λ` means stronger pruning pressure.

---

## Project Structure

```
self_pruning_nn/
├── main.py          # Training loop, experiments, visualisation
├── model.py         # PrunableLinear layer + SelfPruningNet
├── utils.py         # Sparsity loss, accuracy, gate utilities
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the experiments

```bash
python main.py
```

This will:
- Download CIFAR-10 automatically to `./data/`
- Train three models (one per λ value) for 3 epochs each
- Print a results table to stdout
- Save a gate-value histogram for the best model as **`gates.png`**

Expected runtime: ~5–10 minutes on CPU, ~2–3 minutes on GPU.

---

## Results

The table below shows representative results after 3 epochs on CIFAR-10.  
Exact numbers may vary slightly due to random seed effects and hardware.

| λ (lambda) | Test Accuracy | Sparsity (gates < 0.01) |
|------------|:-------------:|:-----------------------:|
| 1e-5       | ~44–46%       | ~5–15%                  |
| 1e-4       | ~42–45%       | ~20–40%                 |
| 1e-3       | ~38–42%       | ~50–75%                 |

**Interpretation:**
- **Low λ (1e-5):** Sparsity loss has minimal influence. The network retains most gates, maximising accuracy.
- **Medium λ (1e-4):** A balance — moderate pruning with acceptable accuracy degradation.
- **High λ (1e-3):** Aggressive pruning. A large fraction of weights are gated to ~0, trading accuracy for extreme sparsity.

> Note: This is a shallow MLP trained for only 3 epochs on a hard dataset. The accuracy numbers reflect the speed/simplicity trade-off intentionally made for demonstration. A deeper model or more epochs would achieve significantly higher accuracy.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Gate scores initialised to 0 | `sigmoid(0) = 0.5` → gates start neutral, neither open nor closed |
| L1 sparsity on sigmoid outputs | Promotes true zeros; L2 would only shrink, not eliminate |
| Adam optimiser | Adaptive learning rates handle the mixed loss landscape well |
| BatchNorm after prunable layers | Stabilises training despite variable weight magnitudes |
| Gradient clipping (max_norm=5) | Prevents occasional large sparsity-loss gradients destabilising weights |

---

## Extending the Project

- **Hard pruning:** After training, set all gates below the threshold to exactly 0 and freeze them.
- **Structured pruning:** Extend the idea to prune entire neurons (row-wise gate vectors).
- **Convolutional layers:** Apply the same gate-score mechanism to `nn.Conv2d` kernels.
- **Schedule λ:** Start with low λ and anneal upward to improve the accuracy/sparsity frontier.
