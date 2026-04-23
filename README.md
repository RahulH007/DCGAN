# SA-DCGAN: Deep Convolutional GAN with Self-Attention

An enhanced DCGAN implementation integrating Self-Attention mechanisms (SAGAN-style) for improved global feature modelling on CIFAR-10.

## Overview

This project implements **SA-DCGAN**, which augments the standard DCGAN architecture (Radford et al., 2015) with Self-Attention layers (Zhang et al., 2019) in both the Generator and Discriminator at 16×16 feature map resolution. The attention mechanism enables long-range dependency modelling that purely convolutional architectures cannot achieve efficiently.

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── attention.py       # Self-Attention layer
│   │   └── sa_dcgan.py        # Generator & Discriminator
│   ├── train.py               # Training pipeline
│   ├── evaluate.py            # Post-training evaluation
│   ├── utils.py               # Utilities
│   └── config.py              # Hyperparameters
├── results/sa_dcgan/          # Training outputs
├── report/report.md           # Research report
└── requirements.txt
```

## Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train
```bash
python -m src.train
```

### Evaluate
```bash
python -m src.evaluate
```

## Configuration

All hyperparameters are centralised in `src/config.py`:

| Parameter | Value |
|-----------|-------|
| Dataset | CIFAR-10 (32×32) |
| Latent dim | 100 |
| Batch size | 128 |
| Learning rate | 0.0002 |
| Epochs | 15 |
| Attention placement | 16×16 feature maps |

## References

- **DCGAN:** Radford et al., "Unsupervised Representation Learning with Deep Convolutional GANs" (ICLR 2016)
- **SAGAN:** Zhang et al., "Self-Attention Generative Adversarial Networks" (ICML 2019)
- **Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
