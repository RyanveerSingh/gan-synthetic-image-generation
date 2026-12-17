"""
models.py - Neural network architectures used in the project.

Contains:
  * Generator          - conditional DCGAN generator  (noise z + class label  -> 1x32x32 image)
  * Discriminator      - conditional discriminator    (image + class label   -> real/fake score)
  * SmallCNN           - classifier used for (a) downstream experiments and
                         (b) as the feature extractor for FID / precision / recall.

Image convention: grayscale, 32x32, pixel values in [-1, 1] (Tanh output).
Fashion-MNIST is 28x28, so we pad it by 2 pixels on each side to get 32x32.
"""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

NUM_CLASSES = 10
Z_DIM = 100
IMG_SIZE = 32
IMG_CHANNELS = 1


def _sn(layer, use_sn: bool):
    """Wrap a layer in spectral normalisation if requested (Miyato et al., 2018)."""
    return spectral_norm(layer) if use_sn else layer


class Generator(nn.Module):
    """
    Conditional DCGAN generator.

    The class label is turned into a learned 'label embedding' (a dense vector),
    which is multiplied element-wise with the noise vector z. This tells the
    generator WHICH class to draw while z controls the style / variation.

    Shape flow (batch dimension omitted):
        z (100) * emb(label) (100)
          -> Linear -> (ngf*4, 4, 4)
          -> ConvT  -> (ngf*2, 8, 8)
          -> ConvT  -> (ngf,   16, 16)
          -> ConvT  -> (1,     32, 32) -> Tanh  (pixels in [-1, 1])
    """

    def __init__(self, z_dim: int = Z_DIM, num_classes: int = NUM_CLASSES, ngf: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.label_emb = nn.Embedding(num_classes, z_dim)

        self.fc = nn.Sequential(
            nn.Linear(z_dim, ngf * 4 * 4 * 4),
            nn.BatchNorm1d(ngf * 4 * 4 * 4),
            nn.ReLU(True),
        )
        self.ngf = ngf
        self.net = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(ngf, IMG_CHANNELS, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = z * self.label_emb(labels)              # condition the noise on the class
        h = self.fc(h).view(-1, self.ngf * 4, 4, 4)  # project to a small 4x4 feature map
        return self.net(h)                           # upsample to a 32x32 image


class Discriminator(nn.Module):
    """
    Conditional discriminator.

    Two conditioning modes:
      * 'concat'     (baseline): the label is embedded as a learned 32x32 map and concatenated
                     to the image as an extra input channel.
      * 'projection' (improved): Miyato & Koyama (2018) projection discriminator.
                     score = psi(phi(x)) + < embed(y), phi(x) >
                     i.e. an unconditional realism score plus an inner product between
                     the image features and a learned class embedding.

    Output: one unbounded score (logit) per image. Higher = "more real".
    """

    def __init__(self, num_classes: int = NUM_CLASSES, ndf: int = 64,
                 use_sn: bool = True, cond: str = "projection"):
        super().__init__()
        assert cond in ("concat", "projection")
        self.cond = cond
        in_ch = IMG_CHANNELS + (1 if cond == "concat" else 0)
        if cond == "concat":
            self.label_map = nn.Embedding(num_classes, IMG_SIZE * IMG_SIZE)

        def block(cin, cout, bn):
            layers = [_sn(nn.Conv2d(cin, cout, 4, 2, 1), use_sn)]
            # BatchNorm is not combined with spectral norm (SN already constrains the layer)
            if bn and not use_sn:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.features = nn.Sequential(
            *block(in_ch, ndf, bn=False),      # 32 -> 16
            *block(ndf, ndf * 2, bn=True),     # 16 -> 8
            *block(ndf * 2, ndf * 4, bn=True), # 8  -> 4
        )
        feat_dim = ndf * 4 * 4 * 4
        self.out = _sn(nn.Linear(feat_dim, 1), use_sn)
        if cond == "projection":
            self.embed = _sn(nn.Embedding(num_classes, feat_dim), use_sn)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.cond == "concat":
            lab = self.label_map(labels).view(-1, 1, IMG_SIZE, IMG_SIZE)
            x = torch.cat([x, lab], dim=1)
        h = self.features(x).flatten(1)
        score = self.out(h).squeeze(1)
        if self.cond == "projection":
            score = score + (self.embed(labels) * h).sum(dim=1)
        return score


class SmallCNN(nn.Module):
    """
    A compact CNN classifier for 1x32x32 images (~0.62M params at width 32, ~0.29M at width 16).

    Used twice in the project:
      1. As the *downstream* model, trained on real / synthetic / mixed data
         to measure how useful synthetic data is.
      2. As the *evaluator*: a copy trained on the full real training set gives
         a 256-d feature vector (penultimate layer) for FID, precision/recall and
         diversity, and its softmax output for the "classifier score" and
         class-consistency accuracy.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32):
        super().__init__()

        def conv_block(cin, cout):
            # Conv -> BatchNorm -> ReLU -> halve the spatial size
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                nn.MaxPool2d(2),
            )

        w = width
        self.body = nn.Sequential(
            conv_block(1, w),          # 32 -> 16
            conv_block(w, w * 2),      # 16 -> 8
            conv_block(w * 2, w * 4),  # 8  -> 4
        )
        self.embed = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(w * 4 * 4 * 4, 256), nn.ReLU(True),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """256-d embedding used for FID / precision / recall / diversity."""
        return self.embed(self.body(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def weights_init(m: nn.Module):
    """DCGAN initialisation (Radford et al., 2015): N(0, 0.02) for conv weights."""
    name = m.__class__.__name__
    if "Conv" in name and hasattr(m, "weight") and m.weight is not None:
        if hasattr(m, "weight_orig"):   # spectrally-normalised layer
            nn.init.normal_(m.weight_orig, 0.0, 0.02)
        else:
            nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
