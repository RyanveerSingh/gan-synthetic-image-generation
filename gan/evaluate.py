"""
evaluate.py - Image quality and diversity evaluation of trained generators.

Step 1 (once): train an "evaluator" classifier (SmallCNN) on the full REAL
training set. Its 256-d penultimate features act as the embedding space for
all distribution metrics (standard Inception-v3 features are designed for
299x299 RGB natural images and are a poor fit for 32x32 grayscale clothing).

Step 2: for each generator, sample 10,000 labelled images (1,000 per class)
and compute:

  FID              Frechet distance between Gaussians fitted to real-test and
                   generated features. Lower = better. (Heusel et al., 2017)
  Classifier Score Inception-Score analogue: exp(E_x KL(p(y|x) || p(y))).
                   Higher = confident AND varied predictions. Max = 10.
  Class accuracy   % of generated images that the evaluator assigns to the
                   class the generator was asked for (label consistency).
  Precision        fraction of generated samples inside the real manifold
                   (fidelity).                 (Kynkaanniemi et al., 2019)
  Recall           fraction of real samples inside the generated manifold
                   (coverage / diversity).
  Diversity ratio  mean pairwise feature distance within a class, generated
                   divided by real. ~1.0 = as varied as real data, <<1 = mode collapse.
  Memorisation     nearest-neighbour pixel distance from generated images to
                   the training set, compared with the same statistic for real
                   test images. Much smaller => the GAN is copying training images.

Usage:  python -m gan.evaluate            (evaluates every runs/*/G*.pt it finds)
Output: results/metrics.json, results/evaluator.json
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

from gan.data import CLASS_NAMES, load_as_tensors
from gan.models import NUM_CLASSES, SmallCNN
from gan.train_gan import ROOT, load_generator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = os.path.join(ROOT, "results")
EVAL_PATH = os.path.join(ROOT, "runs", "evaluator.pt")
EVAL_STEPS = 4000


# ----------------------------------------------------------------------------- classifier training (shared)
def train_classifier(x, y, steps=3000, batch_size=128, lr=1e-3, seed=0, x_syn=None, y_syn=None,
                     log_every=0, width=32):
    """
    Train a SmallCNN for a fixed number of steps.
    If synthetic data is given, every batch is 50% real / 50% synthetic so that a
    tiny real set is not drowned out by a large synthetic set.
    If x is None the model is trained on synthetic data only.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = SmallCNN(NUM_CLASSES, width=width).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def sample(xs, ys, n):
        idx = torch.randint(0, xs.size(0), (n,), generator=g)
        return xs[idx], ys[idx]

    model.train()
    for step in range(steps):
        if x is not None and x_syn is not None:
            xr, yr = sample(x, y, batch_size // 2)
            xs, ys = sample(x_syn, y_syn, batch_size - batch_size // 2)
            xb, yb = torch.cat([xr, xs]), torch.cat([yr, ys])
        elif x is not None:
            xb, yb = sample(x, y, batch_size)
        else:
            xb, yb = sample(x_syn, y_syn, batch_size)
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        # light augmentation: random horizontal flip (clothing is left/right symmetric)
        flip = torch.rand(xb.size(0), device=DEVICE) < 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (step + 1) % log_every == 0:
            print(f"   step {step + 1}/{steps} loss={loss.item():.3f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def accuracy(model, x, y, batch_size=1000):
    correct = 0
    for i in range(0, x.size(0), batch_size):
        pred = model(x[i:i + batch_size].to(DEVICE)).argmax(1).cpu()
        correct += (pred == y[i:i + batch_size]).sum().item()
    return correct / x.size(0)


def get_evaluator():
    """Load the evaluator classifier, training it first if it does not exist."""
    model = SmallCNN(NUM_CLASSES).to(DEVICE)
    if os.path.exists(EVAL_PATH):
        model.load_state_dict(torch.load(EVAL_PATH, map_location=DEVICE))
        model.eval()
        return model
    print("[eval] training evaluator classifier on full real training set ...")
    xtr, ytr = load_as_tensors(train=True)
    xte, yte = load_as_tensors(train=False)
    model = train_classifier(xtr, ytr, steps=EVAL_STEPS, seed=123, log_every=1000)
    acc = accuracy(model, xte, yte)
    print(f"[eval] evaluator test accuracy = {acc:.4f}")
    os.makedirs(os.path.dirname(EVAL_PATH), exist_ok=True)
    torch.save(model.state_dict(), EVAL_PATH)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "evaluator.json"), "w") as f:
        json.dump({"test_accuracy": acc, "steps": EVAL_STEPS}, f, indent=2)
    return model


# ----------------------------------------------------------------------------- metric helpers
@torch.no_grad()
def feats_and_probs(model, x, batch_size=1000):
    fs, ps = [], []
    for i in range(0, x.size(0), batch_size):
        xb = x[i:i + batch_size].to(DEVICE)
        f = model.features(xb)
        fs.append(f.cpu())
        ps.append(F.softmax(model.head(f), dim=1).cpu())
    return torch.cat(fs).numpy().astype(np.float64), torch.cat(ps).numpy()


def fid_from_feats(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps).dot(s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def classifier_score(probs, eps=1e-12):
    py = probs.mean(0, keepdims=True)
    kl = (probs * (np.log(probs + eps) - np.log(py + eps))).sum(1)
    return float(np.exp(kl.mean()))


def _pairwise(a, b):
    a, b = torch.from_numpy(a).float().to(DEVICE), torch.from_numpy(b).float().to(DEVICE)
    return torch.cdist(a, b)


def precision_recall(real_f, fake_f, k=3):
    """Improved precision & recall (Kynkaanniemi et al., 2019) with k-NN manifold radii."""
    def radii(f):
        d = _pairwise(f, f)
        return d.kthvalue(k + 1, dim=1).values  # +1 skips the zero self-distance
    r_real, r_fake = radii(real_f), radii(fake_f)
    d_fr = _pairwise(fake_f, real_f)                         # [n_fake, n_real]
    precision = (d_fr <= r_real[None, :]).any(1).float().mean().item()
    recall = (d_fr.T <= r_fake[None, :]).any(1).float().mean().item()
    return precision, recall


def intra_class_diversity(f, labels):
    vals = []
    for c in range(NUM_CLASSES):
        fc = f[labels == c][:500]
        d = _pairwise(fc, fc)
        n = d.size(0)
        vals.append((d.sum() / (n * (n - 1))).item())
    return vals


@torch.no_grad()
def nn_pixel_distance(queries, bank, batch=500):
    """Min L2 pixel distance from each query image to any image in the bank."""
    bank_f = bank.flatten(1).to(DEVICE)
    out = []
    for i in range(0, queries.size(0), batch):
        q = queries[i:i + batch].flatten(1).to(DEVICE)
        out.append(torch.cdist(q, bank_f).min(1).values.cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def generate(G, n_per_class=1000, seed=0, device=DEVICE):
    g = torch.Generator(device="cpu").manual_seed(seed)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    out = []
    for i in range(0, labels.size(0), 1000):
        yb = labels[i:i + 1000]
        z = torch.randn(yb.size(0), G.z_dim, generator=g)
        out.append(G(z.to(device), yb.to(device)).cpu())
    return torch.cat(out).clamp(-1, 1), labels


# ----------------------------------------------------------------------------- main
def evaluate_generator(G, evaluator, real_cache):
    xg, yg = generate(G)
    fg, pg = feats_and_probs(evaluator, xg)
    real_f, real_y = real_cache["test_f"], real_cache["test_y"]

    # 5,000 random generated samples (all classes) vs 5,000 real test samples
    sub = np.random.default_rng(0).permutation(len(fg))[:5000]
    prec, rec = precision_recall(real_f[:5000], fg[sub])
    div_fake = intra_class_diversity(fg, yg.numpy())
    nn_fake = nn_pixel_distance(xg[::10], real_cache["train_x"])   # 1000 generated images
    return {
        "fid": fid_from_feats(real_f, fg),
        "classifier_score": classifier_score(pg),
        "class_accuracy": float((pg.argmax(1) == yg.numpy()).mean()),
        "per_class_accuracy": {CLASS_NAMES[c]: float((pg.argmax(1)[yg.numpy() == c] == c).mean())
                               for c in range(NUM_CLASSES)},
        "precision": prec,
        "recall": rec,
        "diversity_ratio": float(np.mean(div_fake) / np.mean(real_cache["div_real"])),
        "per_class_diversity_ratio": {CLASS_NAMES[c]: div_fake[c] / real_cache["div_real"][c]
                                      for c in range(NUM_CLASSES)},
        "nn_dist_to_train_mean": float(nn_fake.mean()),
    }


def main():
    os.makedirs(RESULTS, exist_ok=True)
    evaluator = get_evaluator()
    xtr, ytr = load_as_tensors(train=True)
    xte, yte = load_as_tensors(train=False)

    test_f, test_p = feats_and_probs(evaluator, xte)
    train_f, _ = feats_and_probs(evaluator, xtr[:10000])
    cache = {"test_f": test_f, "test_y": yte.numpy(), "train_x": xtr,
             "div_real": intra_class_diversity(test_f, yte.numpy())}

    # Reference values: what a "perfect generator" (real held-out images) scores
    prec, rec = precision_recall(test_f[:5000], train_f[:5000])
    nn_real = nn_pixel_distance(xte[:1000], xtr)
    results = {"real_reference": {
        "fid": fid_from_feats(test_f, train_f),
        "classifier_score": classifier_score(test_p),
        "class_accuracy": float((test_p.argmax(1) == yte.numpy()).mean()),
        "precision": prec, "recall": rec, "diversity_ratio": 1.0,
        "nn_dist_to_train_mean": float(nn_real.mean()),
        "note": "real train images (10k) vs real test images - lower bound for FID",
    }}
    print("[eval] real reference:", {k: v for k, v in results["real_reference"].items() if k != "note"})

    if "--reference-only" in sys.argv:   # lets us train the evaluator before the GANs finish
        return
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "G*.pt"))):
        name = os.path.basename(os.path.dirname(path)) + ("_ema" if "ema" in os.path.basename(path) else "")
        G, _ = load_generator(path, DEVICE)
        m = evaluate_generator(G, evaluator, cache)
        results[name] = m
        print(f"[eval] {name}: FID={m['fid']:.2f} CS={m['classifier_score']:.2f} "
              f"acc={m['class_accuracy']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"div={m['diversity_ratio']:.3f}", flush=True)

    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("[eval] saved results/metrics.json")


if __name__ == "__main__":
    main()
