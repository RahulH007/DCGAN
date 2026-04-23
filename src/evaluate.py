"""
Evaluation script — loads trained SA-DCGAN and generates comparison outputs.

Usage:
    python -m src.evaluate

Generates:
  - A high-quality 8x8 grid of generated images
  - A progression collage showing improvement across epochs
  - Prints model statistics
"""

import os
import glob
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.utils import make_grid

from .config import (
    NZ, NGF, NC, RESULTS_DIR, CHECKPOINT_DIR, SAMPLES_DIR,
)
from .models.sa_dcgan import Generator


def generate_final_samples(device: torch.device, num_images: int = 64):
    """Generate a grid of images from the trained generator."""
    gen_path = os.path.join(CHECKPOINT_DIR, "generator.pth")
    if not os.path.exists(gen_path):
        print(f"[ERROR] No generator checkpoint found at {gen_path}")
        return

    netG = Generator(nz=NZ, ngf=NGF, nc=NC).to(device)
    netG.load_state_dict(torch.load(gen_path, map_location=device, weights_only=True))
    netG.eval()

    noise = torch.randn(num_images, NZ, 1, 1, device=device)
    with torch.no_grad():
        fakes = netG(noise).cpu()

    fakes = (fakes + 1.0) / 2.0  # [-1,1] -> [0,1]
    grid = make_grid(fakes, nrow=8, padding=2)

    save_path = os.path.join(RESULTS_DIR, "final_generated_grid.png")
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.set_title("SA-DCGAN — Final Generated Samples (CIFAR-10)",
                 fontsize=16, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Final generated grid saved to {save_path}")


def create_epoch_progression():
    """Create a horizontal collage showing generated images across epochs."""
    sample_files = sorted(glob.glob(os.path.join(SAMPLES_DIR, "epoch_*.png")))
    if not sample_files:
        print("[WARN] No epoch sample images found; skipping progression collage.")
        return

    # Pick up to 5 evenly spaced epochs
    indices = np.linspace(0, len(sample_files) - 1, min(5, len(sample_files)), dtype=int)
    selected = [sample_files[i] for i in indices]

    fig, axes = plt.subplots(1, len(selected), figsize=(5 * len(selected), 5))
    if len(selected) == 1:
        axes = [axes]

    for ax, fpath in zip(axes, selected):
        img = Image.open(fpath)
        ax.imshow(np.array(img))
        basename = os.path.splitext(os.path.basename(fpath))[0]
        epoch_num = basename.replace("epoch_", "").lstrip("0") or "0"
        ax.set_title(f"Epoch {epoch_num}", fontsize=14, fontweight="bold")
        ax.axis("off")

    plt.suptitle("SA-DCGAN Training Progression on CIFAR-10",
                 fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "epoch_progression.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Epoch progression collage saved to {save_path}")


def print_model_summary(device: torch.device):
    """Print parameter counts and architecture info."""
    netG = Generator(nz=NZ, ngf=NGF, nc=NC).to(device)
    num_params = sum(p.numel() for p in netG.parameters())
    print(f"\n{'='*50}")
    print("SA-DCGAN Generator Summary")
    print(f"{'='*50}")
    print(f"  Latent dim (nz)   : {NZ}")
    print(f"  Feature maps (ngf): {NGF}")
    print(f"  Output channels   : {NC}")
    print(f"  Total parameters  : {num_params:,}")
    print(f"  Self-Attention at  : 16x16 feature maps")
    print(f"{'='*50}\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    print_model_summary(device)
    generate_final_samples(device)
    create_epoch_progression()

    print("\n[INFO] Evaluation complete!")


if __name__ == "__main__":
    main()
