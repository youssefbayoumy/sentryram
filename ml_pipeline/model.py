"""
ml_pipeline/model.py
─────────────────────
CUDA-compatible deep feed-forward network for CICIDS2017 classification.

Architecture
------------
Input (79 float features)
  → BatchNorm1d
  → Linear → BatchNorm1d → GELU → Dropout   (512 units)
  → Linear → BatchNorm1d → GELU → Dropout   (256 units)
  → Linear → BatchNorm1d → GELU → Dropout   (128 units)
  → Linear                                   (num_classes logits)

Design rationale
----------------
* BatchNorm before activations: stabilises training on high-dimensional tabular data.
* GELU instead of ReLU: smoother gradient flow, better performance on tabular tasks.
* Residual connections (skip-style) inside blocks: prevents vanishing gradients.
* Separate classifier head: easy to swap out for fine-tuning.
"""

import logging
from typing import List

import torch
import torch.nn as nn

from . import config

logger = logging.getLogger(__name__)


# ── Building block ─────────────────────────────────────────────────────────────

class MLP_Block(nn.Module):
    """
    Single residual MLP block:  Linear → BN → GELU → Dropout
    with an optional skip projection if in_dim ≠ out_dim.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = config.DROPOUT_RATE):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Project residual if dimensions differ
        self.skip = (
            nn.Linear(in_dim, out_dim, bias=False)
            if in_dim != out_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.skip(x)


# ── Main model ─────────────────────────────────────────────────────────────────

class IntrusionDetectionNet(nn.Module):
    """
    Residual feed-forward network for multi-class network intrusion detection.

    Parameters
    ----------
    num_features  : int   Number of input features (79 for CICIDS2017).
    num_classes   : int   Number of output classes.
    hidden_layers : list  Sizes of hidden MLP blocks.
    dropout       : float Dropout probability (applied inside each block).
    """

    def __init__(
        self,
        num_features:  int,
        num_classes:   int,
        hidden_layers: List[int] = config.HIDDEN_LAYERS,
        dropout:       float     = config.DROPOUT_RATE,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_classes  = num_classes

        # Input normalisation layer
        self.input_bn = nn.BatchNorm1d(num_features)

        # Residual MLP blocks
        dims    = [num_features] + hidden_layers
        blocks  = []
        for in_d, out_d in zip(dims[:-1], dims[1:]):
            blocks.append(MLP_Block(in_d, out_d, dropout))
        self.blocks = nn.Sequential(*blocks)

        # Classification head
        self.head = nn.Linear(hidden_layers[-1], num_classes)

        # Weight initialisation (Kaiming uniform for GELU)
        self._init_weights()

        # Log model parameter count
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "IntrusionDetectionNet — features=%d | classes=%d | params=%s",
            num_features, num_classes, f"{n_params:,}"
        )
        print(
            f"  🧠 Model: {num_features} features → "
            f"{' → '.join(str(h) for h in hidden_layers)} → {num_classes} classes  "
            f"({n_params:,} parameters)"
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  shape (batch_size, num_features)

        Returns
        -------
        torch.Tensor  shape (batch_size, num_classes)  raw logits
        """
        x = self.input_bn(x)
        x = self.blocks(x)
        return self.head(x)
