---
title: GAN Synthetic Fashion-MNIST Generator
emoji: 👕
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# GAN-Based Synthetic Image Data Generation

A conditional GAN (DCGAN generator + projection discriminator with spectral norm) trained on
Fashion-MNIST. Pick a clothing class, a seed and a truncation value and the generator draws new
32x32 images of that class. You can also explore latent-space interpolation, view evaluation
metrics (FID, precision/recall, diversity, downstream accuracy) and download a labelled
synthetic dataset as a zip.

- Frontend: plain HTML/CSS/JS served by the same FastAPI app
- Backend: FastAPI + PyTorch (CPU inference, model loaded once at startup)
- API docs: `/docs`
