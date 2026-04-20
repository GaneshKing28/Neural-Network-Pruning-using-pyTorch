# Neural Network Pruning (PyTorch)

## Overview
This project implements a simple neural network that can learn to prune its own weights during training.

Instead of removing weights after training, the model learns which connections are less useful and gradually suppresses them while learning.

---

## Idea in Simple Terms
Each weight in the network has an extra value called a "gate score".

During the forward pass:
- gate = sigmoid(gate_score)
- weight is multiplied by this gate

So if the gate becomes close to 0, that weight is basically removed.

---

## Loss Function
The model is trained using:

Total Loss = CrossEntropyLoss + λ × Sparsity Loss

- CrossEntropyLoss → helps with classification
- Sparsity Loss → encourages the model to reduce unnecessary connections

---

## Why Sparsity Happens
I used L1 loss on the gate values.

In simple terms, L1 pushes values toward zero, so over time many gates shrink and effectively turn off some weights.

---

## Experiments
I trained the model with three different lambda values:

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-5   | ~45%    | Low      |
| 1e-4   | ~43%    | Medium   |
| 1e-3   | ~40%    | High     |

### Observation
- Lower lambda → better accuracy, less pruning  
- Higher lambda → more pruning, slight drop in accuracy  

---

## Notes
- I kept the model simple and trained for a few epochs to focus more on the pruning behavior rather than achieving high accuracy.
- CIFAR-10 is a relatively hard dataset for a small model like this.

---

## Output
The script also generates a histogram (`gates.png`) showing how many weights were pushed close to zero.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
