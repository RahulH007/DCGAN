"""
Training script for SA-DCGAN on CIFAR-10.

Usage:
    python -m src.train

This will:
  1. Download CIFAR-10 to ./data/
  2. Train the SA-DCGAN Generator & Discriminator for NUM_EPOCHS
  3. Save sample images every SAVE_INTERVAL epochs to results/sa_dcgan/samples/
  4. Save loss curves and final checkpoints to results/sa_dcgan/
"""

import os
import sys
import time
import json
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as dset
import torchvision.transforms as transforms

# project imports
from .config import (
    DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, SAMPLES_DIR,
    NZ, NGF, NDF, NC, IMAGE_SIZE,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, BETA1, BETA2,
    NUM_WORKERS, SAVE_INTERVAL, SEED,
)
from .models.sa_dcgan import Generator, Discriminator
from .utils import weights_init, save_sample_images, save_loss_plot


def main():

    # Training of GPU
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Create output directories
    for d in [DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, SAMPLES_DIR]:
        os.makedirs(d, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1, 1]
    ])

    dataset = dset.CIFAR10(
        root=DATA_DIR,
        download=True,
        transform=transform,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=True,
        pin_memory=True if device.type == "cuda" else False,
    )
    print(f"[INFO] CIFAR-10 loaded — {len(dataset)} images, "
          f"{len(dataloader)} batches/epoch")


    # Instantiate models

    netG = Generator(nz=NZ, ngf=NGF, nc=NC).to(device)
    netD = Discriminator(ndf=NDF, nc=NC).to(device)

    # Apply DCGAN weight initialisation
    netG.apply(weights_init)
    netD.apply(weights_init)

    print(f"\n{'='*60}")
    print("GENERATOR")
    print(f"{'='*60}")
    print(netG)
    num_params_G = sum(p.numel() for p in netG.parameters())
    print(f"Total parameters: {num_params_G:,}")

    print(f"\n{'='*60}")
    print("DISCRIMINATOR")
    print(f"{'='*60}")
    print(netD)
    num_params_D = sum(p.numel() for p in netD.parameters())
    print(f"Total parameters: {num_params_D:,}")
    print()


    #  Loss & optimisers

    criterion = nn.BCELoss()

    optimizerD = optim.Adam(netD.parameters(), lr=LEARNING_RATE, betas=(BETA1, BETA2))
    optimizerG = optim.Adam(netG.parameters(), lr=LEARNING_RATE, betas=(BETA1, BETA2))

    # Labels
    real_label = 1.0
    fake_label = 0.0

    # Fixed noise for visual tracking across epochs
    fixed_noise = torch.randn(64, NZ, 1, 1, device=device)

    #  Training loop

    g_losses = []
    d_losses = []
    epoch_stats = []

    print(f"[INFO] Starting training for {NUM_EPOCHS} epochs …\n")
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_g, epoch_d = 0.0, 0.0
        num_batches = 0

        for i, (real_imgs, _) in enumerate(dataloader):
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)

            #  Update Discriminator 
            netD.zero_grad()

            # Real batch
            label_real = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            output_real = netD(real_imgs).view(-1)
            lossD_real = criterion(output_real, label_real)
            lossD_real.backward()

            # Fake batch
            noise = torch.randn(b_size, NZ, 1, 1, device=device)
            fake_imgs = netG(noise)
            label_fake = torch.full((b_size,), fake_label, dtype=torch.float, device=device)
            output_fake = netD(fake_imgs.detach()).view(-1)
            lossD_fake = criterion(output_fake, label_fake)
            lossD_fake.backward()

            lossD = lossD_real + lossD_fake
            optimizerD.step()

            #  Update Generator 
            netG.zero_grad()
            output_fake_for_G = netD(fake_imgs).view(-1)
            lossG = criterion(output_fake_for_G, label_real)  # wants D to think fake is real
            lossG.backward()
            optimizerG.step()

            # Logging
            g_losses.append(lossG.item())
            d_losses.append(lossD.item())
            epoch_g += lossG.item()
            epoch_d += lossD.item()
            num_batches += 1

        # Epoch summary
        avg_g = epoch_g / num_batches
        avg_d = epoch_d / num_batches
        elapsed = time.time() - start_time
        epoch_stats.append({
            "epoch": epoch,
            "avg_g_loss": round(avg_g, 4),
            "avg_d_loss": round(avg_d, 4),
            "elapsed_sec": round(elapsed, 1),
        })
        print(f"Epoch [{epoch:>2}/{NUM_EPOCHS}]  "
              f"G_loss: {avg_g:.4f}  D_loss: {avg_d:.4f}  "
              f"Time: {elapsed:.0f}s")

        # Save sample images
        if epoch % SAVE_INTERVAL == 0 or epoch == NUM_EPOCHS:
            save_sample_images(netG, fixed_noise, epoch, SAMPLES_DIR)

    total_time = time.time() - start_time
    print(f"\n[INFO] Training completed in {total_time:.1f}s")


    #  Save checkpoints & results

    torch.save(netG.state_dict(), os.path.join(CHECKPOINT_DIR, "generator.pth"))
    torch.save(netD.state_dict(), os.path.join(CHECKPOINT_DIR, "discriminator.pth"))
    print(f"[INFO] Model checkpoints saved to {CHECKPOINT_DIR}")

    # Loss plot
    save_loss_plot(g_losses, d_losses, os.path.join(RESULTS_DIR, "loss_curves.png"))

    # Epoch stats JSON
    stats_path = os.path.join(RESULTS_DIR, "training_stats.json")
    with open(stats_path, "w") as f:
        json.dump(epoch_stats, f, indent=2)
    print(f"[INFO] Training stats saved to {stats_path}")

    # Final summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"  Model          : SA-DCGAN (DCGAN + Self-Attention)")
    print(f"  Dataset        : CIFAR-10 (50,000 train images, 32x32x3)")
    print(f"  Epochs         : {NUM_EPOCHS}")
    print(f"  Batch size     : {BATCH_SIZE}")
    print(f"  Latent dim     : {NZ}")
    print(f"  Learning rate  : {LEARNING_RATE}")
    print(f"  Total time     : {total_time:.1f}s")
    print(f"  Final G_loss   : {epoch_stats[-1]['avg_g_loss']}")
    print(f"  Final D_loss   : {epoch_stats[-1]['avg_d_loss']}")
    print(f"  Samples dir    : {SAMPLES_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
