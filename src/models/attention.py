"""
Self-Attention Layer for GAN architectures.

Implements the self-attention mechanism from:
    Zhang, H., Goodfellow, I., Metaxas, D., & Odena, A. (2019).
    "Self-Attention Generative Adversarial Networks." ICML 2019.

The attention mechanism allows the model to capture long-range spatial
dependencies that standard convolutions cannot model efficiently.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Where Q, K, V are query, key, and value projections obtained via
1x1 convolutions from the input feature map.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    Self-Attention module for convolutional feature maps.

    Given an input feature map x of shape (B, C, H, W):
      1. Project to query  f(x) = W_f * x   (B, C/8, H, W)
      2. Project to key    g(x) = W_g * x   (B, C/8, H, W)
      3. Project to value  h(x) = W_h * x   (B, C, H, W)
      4. Compute attention: attn = softmax(f(x)^T g(x))
      5. Output: o = gamma * (h(x) * attn) + x   (residual)

    The learnable scalar gamma is initialized to 0 so the network
    initially relies on local convolutional features and gradually
    learns to incorporate global attention.

    Args:
        in_channels (int): Number of input channels C.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        # Channel reduction factor for queries and keys (C/8)
        self.query_channels = in_channels // 8

        # 1x1 convolutions for Q, K, V projections
        self.query_conv = nn.Conv2d(in_channels, self.query_channels, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_channels, self.query_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        # Learnable scale parameter, initialized to 0
        self.gamma = nn.Parameter(torch.zeros(1))

        # Softmax over spatial dimensions
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map of shape (B, C, H, W).

        Returns:
            out: Attention-enhanced feature map of shape (B, C, H, W).
        """
        B, C, H, W = x.size()
        N = H * W  # Total number of spatial positions

        # Query: (B, C/8, H, W) -> (B, N, C/8)
        query = self.query_conv(x).view(B, -1, N).permute(0, 2, 1)

        # Key: (B, C/8, H, W) -> (B, C/8, N)
        key = self.key_conv(x).view(B, -1, N)

        # Attention map: (B, N, N) = softmax(Q^T K / sqrt(d_k))
        d_k = self.query_channels
        energy = torch.bmm(query, key) / (d_k ** 0.5)
        attention = self.softmax(energy)

        # Value: (B, C, H, W) -> (B, C, N)
        value = self.value_conv(x).view(B, -1, N)

        # Attended features: (B, C, N)
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)

        # Residual connection with learnable scale
        out = self.gamma * out + x
        return out
