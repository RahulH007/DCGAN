"""
SA-DCGAN: Deep Convolutional GAN with Self-Attention.

Combines the DCGAN architecture (Radford et al., 2015) with
Self-Attention layers (Zhang et al., 2019) to improve global
feature modelling in both Generator and Discriminator.

Architecture adapted for CIFAR-10 (32x32x3 images).
"""

import torch
import torch.nn as nn

from .attention import SelfAttention


class Generator(nn.Module):
    """
    SA-DCGAN Generator.

    Maps a latent vector z ~ N(0, I) of dimension nz to a 32x32x3 image.

    Architecture:
        z (nz,) -> Reshape (nz, 1, 1)
        -> ConvTranspose 4x4, stride 1, pad 0 -> (ngf*4, 4, 4)    [512 channels]
        -> BN + ReLU
        -> ConvTranspose 4x4, stride 2, pad 1 -> (ngf*2, 8, 8)    [256 channels]
        -> BN + ReLU
        -> ConvTranspose 4x4, stride 2, pad 1 -> (ngf, 16, 16)     [128 channels]
        -> BN + ReLU
        -> *** Self-Attention at 16x16 ***
        -> ConvTranspose 4x4, stride 2, pad 1 -> (nc, 32, 32)      [3 channels]
        -> Tanh

    Args:
        nz  (int): Latent vector dimensionality (default: 100).
        ngf (int): Base feature map depth in generator (default: 128).
        nc  (int): Number of output image channels (default: 3).
    """

    def __init__(self, nz: int = 100, ngf: int = 128, nc: int = 3):
        super().__init__()
        self.nz = nz
        self.ngf = ngf

        self.main = nn.Sequential(
            # ----- Block 1: (nz, 1, 1) -> (ngf*4, 4, 4) -----
            nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # ----- Block 2: (ngf*4, 4, 4) -> (ngf*2, 8, 8) -----
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # ----- Block 3: (ngf*2, 8, 8) -> (ngf, 16, 16) -----
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # ----- Self-Attention at 16x16 resolution -----
            SelfAttention(ngf),

            # ----- Block 4: (ngf, 16, 16) -> (nc, 32, 32) -----
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent vector of shape (B, nz, 1, 1).
        Returns:
            Generated image of shape (B, nc, 32, 32) in range [-1, 1].
        """
        return self.main(z)


class Discriminator(nn.Module):
    """
    SA-DCGAN Discriminator.

    Classifies 32x32x3 images as real or fake.

    Architecture:
        Input (nc, 32, 32)
        -> Conv 4x4, stride 2, pad 1 -> (ndf, 16, 16)              [128 channels]
        -> LeakyReLU(0.2)
        -> *** Self-Attention at 16x16 ***
        -> Conv 4x4, stride 2, pad 1 -> (ndf*2, 8, 8)              [256 channels]
        -> BN + LeakyReLU(0.2)
        -> Conv 4x4, stride 2, pad 1 -> (ndf*4, 4, 4)              [512 channels]
        -> BN + LeakyReLU(0.2)
        -> Conv 4x4, stride 1, pad 0 -> (1, 1, 1)
        -> Sigmoid

    Args:
        ndf (int): Base feature map depth in discriminator (default: 128).
        nc  (int): Number of input image channels (default: 3).
    """

    def __init__(self, ndf: int = 128, nc: int = 3):
        super().__init__()
        self.ndf = ndf

        self.main = nn.Sequential(
            # ----- Block 1: (nc, 32, 32) -> (ndf, 16, 16) -----
            # No BatchNorm on first layer of discriminator (DCGAN guideline)
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # ----- Self-Attention at 16x16 resolution -----
            SelfAttention(ndf),

            # ----- Block 2: (ndf, 16, 16) -> (ndf*2, 8, 8) -----
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # ----- Block 3: (ndf*2, 8, 8) -> (ndf*4, 4, 4) -----
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # ----- Block 4: (ndf*4, 4, 4) -> (1, 1, 1) -----
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: Image tensor of shape (B, nc, 32, 32) in range [-1, 1].
        Returns:
            Probability of image being real, shape (B, 1, 1, 1).
        """
        return self.main(img)
