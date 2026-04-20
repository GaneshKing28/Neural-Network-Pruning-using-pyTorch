"""
utils.py
--------
Helper functions:
  - sparsity_loss  : L1 penalty on all gate values (encourages gates → 0)
  - compute_sparsity: fraction of gates below a threshold (evaluation metric)
  - get_all_gates  : collect all gate tensors from the model
"""

import torch
from model import SelfPruningNet


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    Compute the L1 norm of all sigmoid(gate_scores) in the model.

    Why L1?
    -------
    The L1 norm sums the *absolute values* of the gate activations.
    Because sigmoid outputs are already in (0, 1), minimising their L1 sum
    pushes as many gates as possible towards 0 (the minimum achievable value).
    L2 would shrink large gates proportionally but leave small ones almost
    untouched; L1 applies a *constant* gradient regardless of magnitude,
    which is much more effective at driving values all the way to zero.

    Returns a scalar tensor (on the same device as the model).
    """
    total = torch.tensor(0.0, device=next(model.parameters()).device)
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total = total + gates.abs().sum()   # abs() is redundant (gates > 0) but explicit
    return total


def compute_sparsity(model: SelfPruningNet, threshold: float = 1e-2) -> float:
    """
    Return the fraction of gate values that are below `threshold`.

    A gate < threshold means the corresponding weight is effectively zeroed
    out (pruned).  We treat this as the "sparsity level" of the model.
    """
    all_gates = []
    with torch.no_grad():
        for layer in model.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            all_gates.append(gates.cpu().flatten())

    gates_cat = torch.cat(all_gates)
    pruned    = (gates_cat < threshold).float().mean().item()
    return pruned


def get_all_gate_values(model: SelfPruningNet) -> torch.Tensor:
    """Return a flat 1-D tensor of all gate values (for plotting)."""
    all_gates = []
    with torch.no_grad():
        for layer in model.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            all_gates.append(gates.cpu().flatten())
    return torch.cat(all_gates)


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

def compute_accuracy(model: SelfPruningNet,
                     loader,
                     device: torch.device) -> float:
    """Evaluate classification accuracy on a DataLoader."""
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds   = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total
