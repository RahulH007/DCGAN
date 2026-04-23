"""
Utility functions for SA-DCGAN training and evaluation.
"""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for servers / headless
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def weights_init(m: nn.Module):
    """
    Custom weight initialization as per DCGAN paper:
      - Conv / ConvTranspose layers: Normal(mean=0, std=0.02)
      - BatchNorm layers: Normal(mean=1, std=0.02), bias=0

    Args:
        m: A PyTorch module.
    """
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def save_sample_images(
    generator: nn.Module,
    fixed_noise: torch.Tensor,
    epoch: int,
    save_dir: str,
    nrow: int = 8,
):
    """
    Generate and save a grid of sample images from the generator.

    Args:
        generator: The trained generator model.
        fixed_noise: Fixed latent vectors for consistent visual comparison.
        epoch: Current epoch number (used in filename).
        save_dir: Directory to save the image grid.
        nrow: Number of images per row in the grid.
    """
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()
    generator.train()

    # De-normalize from [-1, 1] to [0, 1]
    fake = (fake + 1.0) / 2.0
    grid = make_grid(fake, nrow=nrow, padding=2, normalize=False)

    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.set_title(f"SA-DCGAN — Epoch {epoch}", fontsize=16, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch:03d}.png"), dpi=150)
    plt.close(fig)


def save_loss_plot(
    g_losses: list,
    d_losses: list,
    save_path: str,
):
    """
    Plot and save Generator / Discriminator loss curves.

    Args:
        g_losses: List of generator losses per iteration.
        d_losses: List of discriminator losses per iteration.
        save_path: File path to save the plot.
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(g_losses, label="Generator Loss", alpha=0.8, linewidth=0.8)
    ax.plot(d_losses, label="Discriminator Loss", alpha=0.8, linewidth=0.8)
    ax.set_xlabel("Iteration", fontsize=13)
    ax.set_ylabel("Loss", fontsize=13)
    ax.set_title("SA-DCGAN Training Losses", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Loss plot saved to {save_path}")
