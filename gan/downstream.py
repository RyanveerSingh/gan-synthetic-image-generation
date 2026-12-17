"""
downstream.py - Is the synthetic data actually USEFUL for training a classifier?

All classifiers are the same SmallCNN (width 16), trained for the same number
of steps, and always tested on the REAL Fashion-MNIST test set (10,000 images).

Experiments
  A. TRTR  Train-Real / Test-Real     : 60k real images        (upper reference)
  B. TSTR  Train-Synthetic / Test-Real: 60k GAN images only    (Esteban et al., 2017)
           -> measures how much class information the GAN captured
  B2. Real + synthetic with the full real set (does extra GAN data still help?)
  C. Low-data augmentation: only N real images per class (N = 10, 50, 100, 500),
           trained with and without 60k synthetic images (50/50 batches)
           -> measures whether GAN data helps when real data is scarce

Each setting is repeated with several random seeds; mean and std are reported.

Usage:
  python -m gan.downstream --part real        # experiments needing no GAN (A, C real-only)
  python -m gan.downstream --part synthetic   # GAN experiments (B, B2, C augmented) + merge
  python -m gan.downstream                    # everything
Output: results/downstream.json
"""
import argparse
import json
import os

import numpy as np
import torch

from gan.data import balanced_subset_indices, load_as_tensors
from gan.evaluate import DEVICE, RESULTS, accuracy, generate, train_classifier
from gan.train_gan import ROOT, load_generator

STEPS = 2000          # training steps for every downstream classifier
WIDTH = 16            # SmallCNN width used for downstream experiments
LOW_DATA = (10, 50, 100, 500)
GENERATORS = ("improved_ema", "baseline")   # first one is used for augmentation


def _fit_eval(xr, yr, xs, ys, seed, xte, yte):
    model = train_classifier(xr, yr, STEPS, seed=seed, x_syn=xs, y_syn=ys, width=WIDTH)
    return accuracy(model, xte, yte)


def run(part="all", seeds=3):
    os.makedirs(RESULTS, exist_ok=True)
    xtr, ytr = load_as_tensors(train=True)
    xte, yte = load_as_tensors(train=False)
    real_path = os.path.join(RESULTS, "downstream_real.json")

    experiments = []

    def record(setting, n_real, source, accs):
        r = dict(setting=setting, real_per_class=n_real, synthetic=source,
                 acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)), accs=accs)
        experiments.append(r)
        print(f"[downstream] {setting:28s} real/class={n_real!s:5s} synth={source!s:14s} "
              f"acc={r['acc_mean']:.4f} +- {r['acc_std']:.4f}", flush=True)

    # ---------------- real-only experiments (no GAN needed) ----------------
    if part in ("real", "all") or not os.path.exists(real_path):
        record("TRTR (real only)", 6000, None,
               [_fit_eval(xtr, ytr, None, None, s, xte, yte) for s in range(seeds)])
        for n in LOW_DATA:
            accs = []
            for s in range(seeds):
                idx = torch.from_numpy(balanced_subset_indices(ytr, n, seed=s))
                accs.append(_fit_eval(xtr[idx], ytr[idx], None, None, s, xte, yte))
            record("Low-data real only", n, None, accs)
        with open(real_path, "w") as f:
            json.dump(experiments, f, indent=2)
    else:
        experiments.extend(json.load(open(real_path)))
    if part == "real":
        return

    # ---------------- experiments with synthetic data ----------------
    synth = {}
    for name in GENERATORS:
        run_dir, fname = (name[:-4], "G_ema.pt") if name.endswith("_ema") else (name, "G.pt")
        G, _ = load_generator(os.path.join(ROOT, "runs", run_dir, fname), DEVICE)
        synth[name] = generate(G, n_per_class=6000, seed=1)   # 60k labelled synthetic images
        print(f"[downstream] generated 60k images with {name}", flush=True)
    best = GENERATORS[0]
    xs, ys = synth[best]

    for name, (xg, yg) in synth.items():
        record("TSTR (synthetic only)", 0, name,
               [_fit_eval(None, None, xg, yg, s, xte, yte) for s in range(seeds)])
    record("Real + synthetic (full)", 6000, best,
           [_fit_eval(xtr, ytr, xs, ys, s, xte, yte) for s in range(seeds)])
    for n in LOW_DATA:
        accs = []
        for s in range(seeds):
            idx = torch.from_numpy(balanced_subset_indices(ytr, n, seed=s))   # same subsets as real-only
            accs.append(_fit_eval(xtr[idx], ytr[idx], xs, ys, s, xte, yte))
        record("Low-data real + synthetic", n, best, accs)

    order = ["TRTR (real only)", "TSTR (synthetic only)", "Real + synthetic (full)",
             "Low-data real only", "Low-data real + synthetic"]
    experiments.sort(key=lambda e: (order.index(e["setting"]), e["real_per_class"]))
    out = {"steps": STEPS, "classifier_width": WIDTH, "seeds": seeds, "experiments": experiments}
    with open(os.path.join(RESULTS, "downstream.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("[downstream] saved results/downstream.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["real", "synthetic", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    run(args.part, args.seeds)
