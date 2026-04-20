"""
model.py
--------
Defines the PrunableLinear layer and the full self-pruning neural network.

Key idea: each weight has a learned "gate score". During the forward pass,
gates = sigmoid(gate_scores) are multiplied element-wise onto the weights.
The sparsity loss (in utils.py) penalises large gate values, pushing them
towards zero and effectively pruning those connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns to prune its own weights.

    In addition to `weight` and `bias`, it maintains `gate_scores` (same shape
    as `weight`). At forward time:
        gates        = sigmoid(gate_scores)        # values in (0, 1)
        pruned_weight = weight * gates             # element-wise mask
        output        = x @ pruned_weight.T + bias

    When the sparsity loss drives gate_scores to very negative values,
    sigmoid(gate_scores) → 0, so those weights are effectively zero ("pruned").
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard learnable parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Gate scores – initialised near zero so gates start ~0.5 (neutral)
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming initialisation for the weights (good default for ReLU nets)
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # (out, in), in [0,1]
        pruned_weight = self.weight * gates               # soft masking
        return F.linear(x, pruned_weight, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class SelfPruningNet(nn.Module):
    """
    Simple MLP for CIFAR-10 (32×32×3 = 3072 input features, 10 classes).

    Architecture:
        Flatten → PrunableLinear(3072 → 512) → ReLU → BatchNorm
                → PrunableLinear(512  → 256) → ReLU → BatchNorm
                → PrunableLinear(256  → 10)
    """

    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()

        self.fc1 = PrunableLinear(3072, 512)
        self.bn1  = nn.BatchNorm1d(512)

        self.fc2 = PrunableLinear(512, 256)
        self.bn2  = nn.BatchNorm1d(256)

        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)

        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)          # raw logits – loss uses CrossEntropyLoss

        return x

    def prunable_layers(self):
        """Yield all PrunableLinear modules in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module
