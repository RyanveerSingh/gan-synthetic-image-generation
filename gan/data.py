"""
data.py - Dataset loading and preprocessing.

Domain: Fashion-MNIST (Xiao et al., 2017) - 70,000 grayscale 28x28 images of
10 clothing categories (60k train / 10k test). It is a harder drop-in
replacement for MNIST and is a standard benchmark for small-scale GAN studies.

Preprocessing:
  * Pad 28x28 -> 32x32 (power of two makes the up/down-sampling clean)
  * Convert to tensor (values in [0, 1])
  * Normalise to [-1, 1] to match the generator's Tanh output
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

TRANSFORM = transforms.Compose([
    transforms.Pad(2),                      # 28x28 -> 32x32
    transforms.ToTensor(),                  # [0, 255] -> [0, 1]
    transforms.Normalize((0.5,), (0.5,)),   # [0, 1]   -> [-1, 1]
])


def get_dataset(train: bool = True):
    return datasets.FashionMNIST(DATA_ROOT, train=train, download=True, transform=TRANSFORM)


def get_loader(train: bool = True, batch_size: int = 128, shuffle: bool = True, num_workers: int = 0):
    return DataLoader(get_dataset(train), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=train, pin_memory=torch.cuda.is_available())


def load_as_tensors(train: bool = True):
    """Load the whole split into memory as (images[N,1,32,32] in [-1,1], labels[N])."""
    ds = get_dataset(train)
    x = ds.data.float().div(255.0).unsqueeze(1)                 # N,1,28,28 in [0,1]
    x = torch.nn.functional.pad(x, (2, 2, 2, 2)) * 2.0 - 1.0     # N,1,32,32 in [-1,1]
    y = ds.targets.clone().long()
    return x, y


def balanced_subset_indices(labels: torch.Tensor, per_class: int, seed: int = 0):
    """Pick `per_class` random examples of every class (used for low-data experiments)."""
    rng = np.random.default_rng(seed)
    labels = labels.cpu().numpy()
    idx = []
    for c in range(len(CLASS_NAMES)):
        cls_idx = np.where(labels == c)[0]
        idx.extend(rng.choice(cls_idx, per_class, replace=False).tolist())
    return np.array(idx)
