"""
make_figures.py - Produce every figure and table used in the report.

Usage:  python -m gan.make_figures
Output: results/figures/*.png, results/results_tables.md
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid

from gan.data import CLASS_NAMES, load_as_tensors
from gan.evaluate import DEVICE, RESULTS
from gan.train_gan import ROOT, load_generator

FIG = os.path.join(RESULTS, "figures")
COLORS = {"baseline": "#d1495b", "improved": "#2e86ab", "improved_ema": "#1b4965", "real": "#555555"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _show_grid(ax, imgs, nrow, title=None):
    g = make_grid(imgs, nrow=nrow, normalize=True, value_range=(-1, 1), pad_value=1.0)
    ax.imshow(g.permute(1, 2, 0).numpy(), cmap="gray", interpolation="nearest")
    ax.axis("off")
    if title:
        ax.set_title(title)


def _gens():
    out = {}
    for name, rel in [("baseline", "baseline/G.pt"), ("improved_ema", "improved/G_ema.pt")]:
        p = os.path.join(ROOT, "runs", rel)
        if os.path.exists(p):
            out[name] = load_generator(p, DEVICE)[0]
    return out


@torch.no_grad()
def fig_samples(gens):
    """Real vs generated 10x10 grids (one row per class)."""
    xte, yte = load_as_tensors(train=False)
    real = torch.cat([xte[yte == c][:10] for c in range(10)])
    torch.manual_seed(7)
    z = torch.randn(100, 100, device=DEVICE)
    y = torch.arange(10, device=DEVICE).repeat_interleave(10)
    panels = [("Real (test set)", real)] + [(n, G(z, y).cpu()) for n, G in gens.items()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
    for ax, (t, imgs) in zip(np.atleast_1d(axes), panels):
        _show_grid(ax, imgs, 10, t)
    ax0 = np.atleast_1d(axes)[0]
    for c, name in enumerate(CLASS_NAMES):
        ax0.text(-4, 17 + c * 34, name, ha="right", va="center", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "samples_comparison.png"), bbox_inches="tight")
    plt.close()


def fig_losses():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for v in ["baseline", "improved"]:
        p = os.path.join(ROOT, "runs", v, "history.json")
        if not os.path.exists(p):
            continue
        h = json.load(open(p))["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["d_loss"] for r in h], color=COLORS[v], label=f"{v} D")
        axes[0].plot(ep, [r["g_loss"] for r in h], color=COLORS[v], ls="--", label=f"{v} G")
        axes[1].plot(ep, [r["d_real"] for r in h], color=COLORS[v], label=f"{v} D(x) real")
        axes[1].plot(ep, [r["d_fake"] for r in h], color=COLORS[v], ls="--", label=f"{v} D(G(z)) fake")
    axes[0].set(title="Training losses", xlabel="epoch", ylabel="loss")
    axes[1].set(title="Mean discriminator score (logit)", xlabel="epoch", ylabel="score")
    for a in axes:
        a.legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "training_curves.png"), bbox_inches="tight")
    plt.close()


def fig_progress():
    """Fixed-noise samples at several epochs (improved model)."""
    from PIL import Image
    sdir = os.path.join(ROOT, "runs", "improved", "samples")
    if not os.path.isdir(sdir):
        return
    files = sorted(os.listdir(sdir))
    pick = sorted(set([files[0], files[len(files) // 4], files[len(files) // 2], files[-1]]))
    fig, axes = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.4))
    for ax, f in zip(axes, pick):
        ax.imshow(Image.open(os.path.join(sdir, f)), cmap="gray")
        ax.set_title(f.replace(".png", "").replace("_", " "))
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "training_progress.png"), bbox_inches="tight")
    plt.close()


@torch.no_grad()
def fig_interpolation(gens):
    G = gens.get("improved_ema")
    if G is None:
        return
    torch.manual_seed(3)
    za, zb = torch.randn(1, 100, device=DEVICE), torch.randn(1, 100, device=DEVICE)
    t = torch.linspace(0, 1, 10, device=DEVICE)[:, None]
    rows = []
    for c in range(10):
        z = (1 - t) * za + t * zb
        rows.append(G(z, torch.full((10,), c, device=DEVICE)).cpu())
    fig, ax = plt.subplots(figsize=(5, 5.2))
    _show_grid(ax, torch.cat(rows), 10, "Latent interpolation (same z path, every class)")
    plt.savefig(os.path.join(FIG, "interpolation.png"), bbox_inches="tight")
    plt.close()


@torch.no_grad()
def fig_nearest_neighbours(gens):
    """Generated samples next to their nearest training image (memorisation check)."""
    G = gens.get("improved_ema")
    if G is None:
        return
    xtr, _ = load_as_tensors(train=True)
    torch.manual_seed(11)
    y = torch.arange(10, device=DEVICE)
    fake = G(torch.randn(10, 100, device=DEVICE), y).cpu()
    d = torch.cdist(fake.flatten(1).to(DEVICE), xtr.flatten(1).to(DEVICE))
    nn_idx = d.topk(3, largest=False).indices.cpu()
    imgs = torch.cat([torch.cat([fake[i:i + 1], xtr[nn_idx[i]]]) for i in range(10)])
    fig, ax = plt.subplots(figsize=(3.2, 7.5))
    _show_grid(ax, imgs, 4, "Generated | 3 nearest training images")
    plt.savefig(os.path.join(FIG, "nearest_neighbours.png"), bbox_inches="tight")
    plt.close()


@torch.no_grad()
def fig_truncation(gens):
    G = gens.get("improved_ema")
    if G is None:
        return
    torch.manual_seed(5)
    z = torch.randn(10, 100, device=DEVICE)
    y = torch.full((10,), 0, device=DEVICE)
    rows = [G((z * s), y).cpu() for s in [0.25, 0.5, 1.0, 1.5]]
    fig, ax = plt.subplots(figsize=(5, 2.4))
    _show_grid(ax, torch.cat(rows), 10, "Truncation scale 0.25 / 0.5 / 1.0 / 1.5 (rows)")
    plt.savefig(os.path.join(FIG, "truncation.png"), bbox_inches="tight")
    plt.close()


def fig_metrics(m):
    names = [n for n in ["baseline", "improved", "improved_ema"] if n in m]
    keys = [("fid", "FID (lower better)"), ("precision", "Precision"), ("recall", "Recall"),
            ("class_accuracy", "Class accuracy"), ("diversity_ratio", "Diversity ratio")]
    fig, axes = plt.subplots(1, len(keys), figsize=(13, 2.8))
    for ax, (k, t) in zip(axes, keys):
        vals = [m[n][k] for n in names]
        ax.bar(names, vals, color=[COLORS[n] for n in names])
        if k != "fid":
            ax.axhline(m["real_reference"][k], color="k", ls=":", lw=1, label="real data")
        else:
            ax.axhline(m["real_reference"][k], color="k", ls=":", lw=1, label="real vs real")
        ax.set_title(t)
        ax.tick_params(axis="x", rotation=25, labelsize=7)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
    axes[0].legend(fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "quality_metrics.png"), bbox_inches="tight")
    plt.close()

    # per-class accuracy / diversity for the best model
    best = "improved_ema" if "improved_ema" in m else names[-1]
    acc = [m[best]["per_class_accuracy"][c] for c in CLASS_NAMES]
    div = [m[best]["per_class_diversity_ratio"][c] for c in CLASS_NAMES]
    x = np.arange(10)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(x - 0.2, acc, 0.4, label="class accuracy", color="#2e86ab")
    ax.bar(x + 0.2, div, 0.4, label="diversity ratio", color="#f4a259")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xticks(x, CLASS_NAMES, rotation=30, fontsize=7)
    ax.set_title(f"Per-class quality of {best}")
    ax.legend(frameon=False, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "per_class.png"), bbox_inches="tight")
    plt.close()


def fig_downstream(d):
    ex = d["experiments"]
    low_r = [e for e in ex if e["setting"] == "Low-data real only"]
    low_a = [e for e in ex if e["setting"] == "Low-data real + synthetic"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    if low_r:
        n = [e["real_per_class"] for e in low_r]
        axes[0].errorbar(n, [e["acc_mean"] for e in low_r], [e["acc_std"] for e in low_r],
                         marker="o", color=COLORS["real"], label="real only", capsize=3)
        if low_a:
            axes[0].errorbar(n, [e["acc_mean"] for e in low_a], [e["acc_std"] for e in low_a],
                             marker="s", color=COLORS["improved_ema"], label="real + 60k synthetic", capsize=3)
        axes[0].set_xscale("log")
        axes[0].set(xlabel="real images per class", ylabel="test accuracy (real test set)",
                    title="Low-data augmentation")
        axes[0].legend(frameon=False)
    bars = [e for e in ex if e["setting"] in ("TRTR (real only)", "TSTR (synthetic only)",
                                                "Real + synthetic (full)")]
    labels = [f"{e['setting'].split(' (')[0]}\n{e['synthetic'] or 'real'}" for e in bars]
    axes[1].bar(range(len(bars)), [e["acc_mean"] for e in bars], yerr=[e["acc_std"] for e in bars],
                color=["#555555" if e["synthetic"] is None else COLORS.get(e["synthetic"], "#888") for e in bars],
                capsize=3)
    axes[1].set_xticks(range(len(bars)), labels, fontsize=7)
    axes[1].set_ylim(min(e["acc_mean"] for e in bars) - 0.05, 1.0)
    for i, e in enumerate(bars):
        axes[1].text(i, e["acc_mean"] + 0.005, f"{e['acc_mean']:.3f}", ha="center", fontsize=7)
    axes[1].set_title("Full-size training sets")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "downstream.png"), bbox_inches="tight")
    plt.close()


def tables(m, d, ev):
    lines = ["# Results tables\n"]
    if ev:
        lines.append(f"Evaluator classifier accuracy on real test set: **{ev['test_accuracy']:.4f}**\n")
    if m:
        lines.append("## Image quality and diversity (10,000 generated images, 1,000 per class)\n")
        lines.append("| Model | FID ↓ | Classifier score ↑ | Class acc. ↑ | Precision ↑ | Recall ↑ | Diversity ratio (→1) | NN dist. to train |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for n in ["real_reference", "baseline", "improved", "improved_ema"]:
            if n in m:
                r = m[n]
                lines.append(f"| {n} | {r['fid']:.2f} | {r['classifier_score']:.2f} | {r['class_accuracy']:.3f} | "
                             f"{r['precision']:.3f} | {r['recall']:.3f} | {r['diversity_ratio']:.3f} | "
                             f"{r['nn_dist_to_train_mean']:.2f} |")
        lines.append("")
    if d:
        lines.append(f"## Downstream classification (SmallCNN, {d['steps']} steps, mean ± std over {d['seeds']} seeds, real test set)\n")
        lines.append("| Setting | Real imgs / class | Synthetic source | Accuracy |")
        lines.append("|---|---|---|---|")
        for e in d["experiments"]:
            lines.append(f"| {e['setting']} | {e['real_per_class']} | {e['synthetic'] or '-'} | "
                         f"{100 * e['acc_mean']:.2f} ± {100 * e['acc_std']:.2f} % |")
    with open(os.path.join(RESULTS, "results_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    gens = _gens()
    fig_samples(gens); fig_losses(); fig_progress()
    fig_interpolation(gens); fig_nearest_neighbours(gens); fig_truncation(gens)
    m, d, ev = _load("metrics.json"), _load("downstream.json"), _load("evaluator.json")
    if m:
        fig_metrics(m)
    if d:
        fig_downstream(d)
    tables(m, d, ev)
    print("[figures] saved to", FIG)


if __name__ == "__main__":
    main()
