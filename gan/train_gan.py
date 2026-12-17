"""
train_gan.py - Train a conditional GAN on Fashion-MNIST.

Two configurations are compared in the report:

  baseline : DCGAN-style cGAN, label concatenated to the discriminator input,
             BatchNorm in D, standard non-saturating BCE GAN loss.
             python -m gan.train_gan --variant baseline

  improved : spectral normalisation in D, projection discriminator,
             hinge loss, two-time-scale learning rates (TTUR) and an EMA
             (exponential moving average) copy of the generator.
             python -m gan.train_gan --variant improved

Outputs go to runs/<variant>/ :
  G.pt / G_ema.pt   generator weights (+ config)
  D.pt              discriminator weights
  history.json      per-epoch losses and D(x) / D(G(z)) statistics
  samples/epoch_XXX.png   fixed-noise sample grids (one row per class)
"""
import argparse
import copy
import json
import os
import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from gan.data import get_loader
from gan.models import Discriminator, Generator, NUM_CLASSES, Z_DIM, weights_init

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VARIANTS = {
    "baseline": dict(loss="bce", use_sn=False, cond="concat",
                     lr_g=2e-4, lr_d=2e-4, betas=(0.5, 0.999), ema=False),
    "improved": dict(loss="hinge", use_sn=True, cond="projection",
                     lr_g=2e-4, lr_d=4e-4, betas=(0.0, 0.9), ema=True),
}


# ----------------------------------------------------------------------------- losses
def d_loss_fn(kind, real_scores, fake_scores):
    """Discriminator loss: push real scores up and fake scores down."""
    if kind == "bce":
        return (F.binary_cross_entropy_with_logits(real_scores, torch.ones_like(real_scores)) +
                F.binary_cross_entropy_with_logits(fake_scores, torch.zeros_like(fake_scores)))
    # hinge loss (Lim & Ye 2017; Miyato et al. 2018)
    return F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()


def g_loss_fn(kind, fake_scores):
    """Generator loss: make the discriminator score fakes as real."""
    if kind == "bce":   # non-saturating loss: maximise log D(G(z))
        return F.binary_cross_entropy_with_logits(fake_scores, torch.ones_like(fake_scores))
    return -fake_scores.mean()  # hinge generator loss


@torch.no_grad()
def update_ema(ema_model, model, decay=0.999):
    """EMA of generator weights - gives smoother, higher-quality samples at test time."""
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


# ----------------------------------------------------------------------------- training
def train(variant="improved", epochs=30, batch_size=128, seed=42, out_dir=None, ngf=64, ndf=64):
    cfg = VARIANTS[variant]
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = out_dir or os.path.join(ROOT, "runs", variant)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    print(f"[train] variant={variant} device={device} cfg={cfg}")

    loader = get_loader(train=True, batch_size=batch_size)

    G = Generator(Z_DIM, NUM_CLASSES, ngf).to(device)
    D = Discriminator(NUM_CLASSES, ndf, use_sn=cfg["use_sn"], cond=cfg["cond"]).to(device)
    G.apply(weights_init)
    D.apply(weights_init)
    G_ema = copy.deepcopy(G).eval() if cfg["ema"] else None

    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=cfg["betas"])
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=cfg["betas"])

    # Fixed noise: 10 samples for each of the 10 classes -> 10x10 grid, row = class
    fixed_z = torch.randn(100, Z_DIM, device=device)
    fixed_y = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)

    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        sums = dict(d_loss=0.0, g_loss=0.0, d_real=0.0, d_fake=0.0)
        n = 0
        for real, labels in loader:
            real, labels = real.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            bs = real.size(0)

            # ---- 1) update D: real images with true labels vs. generated images ----
            z = torch.randn(bs, Z_DIM, device=device)
            fake = G(z, labels)
            real_scores = D(real, labels)
            fake_scores = D(fake.detach(), labels)      # detach: do not update G here
            d_loss = d_loss_fn(cfg["loss"], real_scores, fake_scores)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            # ---- 2) update G: fool D on freshly generated images ----
            z = torch.randn(bs, Z_DIM, device=device)
            gen_labels = torch.randint(0, NUM_CLASSES, (bs,), device=device)
            g_loss = g_loss_fn(cfg["loss"], D(G(z, gen_labels), gen_labels))
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            if G_ema is not None:
                update_ema(G_ema, G)

            sums["d_loss"] += d_loss.item(); sums["g_loss"] += g_loss.item()
            sums["d_real"] += real_scores.mean().item(); sums["d_fake"] += fake_scores.mean().item()
            n += 1

        rec = {k: v / n for k, v in sums.items()}
        rec.update(epoch=epoch, time_s=round(time.time() - t0, 1))
        history.append(rec)
        print(f"[epoch {epoch:3d}/{epochs}] D={rec['d_loss']:.3f} G={rec['g_loss']:.3f} "
              f"D(x)={rec['d_real']:.2f} D(G(z))={rec['d_fake']:.2f} t={rec['time_s']}s", flush=True)

        sampler = G_ema if G_ema is not None else G
        sampler.eval()
        with torch.no_grad():
            grid = sampler(fixed_z, fixed_y)
        save_image(grid, os.path.join(out_dir, "samples", f"epoch_{epoch:03d}.png"),
                   nrow=10, normalize=True, value_range=(-1, 1))

    meta = dict(variant=variant, z_dim=Z_DIM, num_classes=NUM_CLASSES, ngf=ngf, ndf=ndf,
                epochs=epochs, batch_size=batch_size, seed=seed, **{k: v for k, v in cfg.items()})
    torch.save({"state_dict": G.state_dict(), "meta": meta}, os.path.join(out_dir, "G.pt"))
    if G_ema is not None:
        torch.save({"state_dict": G_ema.state_dict(), "meta": meta}, os.path.join(out_dir, "G_ema.pt"))
    torch.save({"state_dict": D.state_dict(), "meta": meta}, os.path.join(out_dir, "D.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"meta": meta, "history": history}, f, indent=2)
    print(f"[train] done in {time.time() - t0:.0f}s -> {out_dir}")
    return out_dir


def load_generator(path, device="cpu"):
    """Load a saved generator checkpoint (used by evaluation and the web app)."""
    ckpt = torch.load(path, map_location=device)
    meta = ckpt["meta"]
    G = Generator(meta["z_dim"], meta["num_classes"], meta["ngf"]).to(device)
    G.load_state_dict(ckpt["state_dict"])
    G.eval()
    return G, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="improved")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ngf", type=int, default=32, help="generator width (base number of filters)")
    ap.add_argument("--ndf", type=int, default=32, help="discriminator width (base number of filters)")
    args = ap.parse_args()
    train(args.variant, args.epochs, args.batch_size, args.seed, ngf=args.ngf, ndf=args.ndf)
