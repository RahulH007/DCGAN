"""
Configuration and hyperparameters for SA-DCGAN training on CIFAR-10.
"""

import os

# ---------- Paths ----------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "sa_dcgan")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
SAMPLES_DIR = os.path.join(RESULTS_DIR, "samples")

# ---------- Model ----------
NZ = 100          # Latent vector dimension
NGF = 128         # Generator feature map depth
NDF = 128         # Discriminator feature map depth
NC = 3            # Number of image channels (RGB)
IMAGE_SIZE = 32   # CIFAR-10 spatial dimension

# ---------- Training ----------
BATCH_SIZE = 128
NUM_EPOCHS = 50
LEARNING_RATE = 0.0002
BETA1 = 0.5       # Adam beta1
BETA2 = 0.999     # Adam beta2

# ---------- Miscellaneous ----------
NUM_WORKERS = 2
SAVE_INTERVAL = 1   # Save sample images every N epochs
SEED = 42
