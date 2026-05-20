"""
HumanLoop v2 — RMSNorm (Root Mean Square Layer Normalization)
=============================================================
Faster alternative to LayerNorm. No mean subtraction, no bias.
Used in LLaMA, Mistral, and other modern transformer architectures.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.
    
    Unlike LayerNorm, RMSNorm does not subtract the mean or use a bias term.
    This makes it ~10-15% faster while maintaining comparable performance.
    
    Reference: https://arxiv.org/abs/1910.07467
    """
    
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm: normalize by RMS, then scale by learnable weight."""
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
