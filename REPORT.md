# GAN-Based Synthetic Image Data Generation: A Conditional GAN Pipeline for Fashion-MNIST and an Evaluation of Quality, Diversity and Downstream Utility

**Neural Networks and Deep Learning Lab — Project Report**

[Student 1 Name, Roll No.]
[Student 2 Name, Roll No.]

18 December 2026

---

## Abstract

Synthetic data from generative models is often proposed as a remedy for small, imbalanced or privacy-restricted image datasets. Whether such data is actually useful, however, cannot be judged from how the images look. We build a complete pipeline for class-conditional synthetic image generation on Fashion-MNIST (10 clothing classes, 32×32 grayscale) and evaluate it along three axes: image quality, diversity, and usefulness for training a downstream classifier. Two conditional GANs of equal size (0.38M-parameter generator) are compared. The first is a DCGAN-style baseline with label concatenation and the non-saturating loss. The second is an improved variant with a spectrally normalised projection discriminator, hinge loss, two-time-scale learning rates and an exponential moving average (EMA) of generator weights. Both were trained for 20 epochs on CPU (about 61 minutes each). We measure quality and diversity in the feature space of a domain-specific evaluator CNN (92.53% real test accuracy). Over the baseline, the improved model lowers the Fréchet distance (FID) from 13.80 to 9.73, and to 7.90 with EMA (the real-vs-real reference is 1.13). It also raises recall from 0.645 to 0.691 and the intra-class diversity ratio from 0.931 to 0.959, while precision stays at about 0.88 and class consistency at about 91%. A nearest-neighbour check finds no evidence of memorisation. A classifier trained only on 60,000 synthetic images reaches 86.09% (improved+EMA) and 86.81% (baseline) on the real test set, against 90.46% for training on real data. So the model with the better FID is not the better source of training data. Adding synthetic data to very small real subsets gives large gains (73.64% → 86.11% with 10 real images per class). This gain is an optimistic upper bound, because the GAN itself was trained on the full real training set. With all real data available, adding synthetic data slightly hurts accuracy (90.46% → 89.49%).

---

## 1. Introduction

Deep neural networks need large labelled datasets. In many practical settings such data is scarce, for example in medical imaging, industrial defect inspection or rare-event recognition. Sometimes it cannot be shared because of privacy constraints, and often it is heavily class-imbalanced. Generative models offer a possible way around these problems. If a model can learn the data distribution, it can produce an unlimited supply of new labelled samples. These samples could augment a small dataset, rebalance rare classes, or replace sensitive records with synthetic stand-ins. Generative adversarial networks (GANs) [1] are especially attractive here because they produce sharp samples in a single forward pass.

Whether synthetic data is *useful* is a separate question from whether it *looks* realistic. A generator can produce perfect-looking images of only a few prototypical items, which is mode collapse. It can also produce varied images whose class identity is ambiguous, or it can simply reproduce its training images. Each of these failures affects a downstream model differently. A credible synthetic-data pipeline therefore has to be evaluated on several complementary axes. This project studies three research questions:

- **RQ1 (Quality).** How realistic and class-consistent are the generated images, and how much do established GAN stabilisation techniques improve fidelity over a DCGAN baseline?
- **RQ2 (Diversity).** Do the generators cover the full variability of the real data, or do they collapse onto a subset of modes? Do they memorise training images?
- **RQ3 (Usefulness).** Can a classifier trained on synthetic data perform well on *real* test data? Does adding synthetic data help when real data is scarce or abundant?

**Contributions.**
1. An end-to-end, reproducible PyTorch pipeline for class-conditional image synthesis on Fashion-MNIST. It contains two GAN variants with identical generator architectures, so the effect of the discriminator, loss and optimisation changes can be isolated.
2. An evaluation protocol suited to small grayscale images. It uses a domain-specific feature extractor for FID, classifier score, improved precision/recall, intra-class diversity and a pixel-space memorisation check, and it reports real-vs-real reference values for calibration.
3. A downstream study: train-real/test-real (TRTR), train-synthetic/test-real (TSTR), real+synthetic, and a low-data augmentation sweep over 10–500 real images per class, each with three seeds.
4. An honest analysis of two non-obvious findings. First, better FID did not translate into better TSTR accuracy. Second, the low-data augmentation gains are affected by information leakage.
5. A deployed web application (FastAPI + Docker, deployed on Render.com) that serves the trained generator and exports labelled synthetic datasets.

---

## 2. Background and Related Work

**Generative adversarial networks.** A GAN [1] trains a generator $G$ and a discriminator $D$ in a two-player game. $D$ learns to separate real from generated samples, and $G$ learns to fool $D$. Goodfellow et al. also proposed the *non-saturating* generator loss, which gives stronger gradients early in training. DCGAN [2] established architectural guidelines that made convolutional GANs train reliably: strided (transposed) convolutions, batch normalisation, ReLU in $G$, LeakyReLU in $D$, a Tanh output, Adam with $\beta_1=0.5$, and $\mathcal{N}(0,0.02)$ initialisation. Our baseline follows these guidelines.

**Conditional GANs.** Mirza and Osindero [3] conditioned both networks on side information $y$ (here the class label), which lets us request samples of a specific class. This is essential for producing *labelled* synthetic data. AC-GAN [4] adds an auxiliary classification head to $D$. The projection discriminator [5] instead adds an inner product between a learned class embedding and the discriminator's features. This formulation follows from a log-likelihood-ratio view of the conditional density and performs better than input concatenation.

**Stabilisation.** Spectral normalisation (SN) [6] divides each weight matrix of $D$ by its largest singular value. This constrains the discriminator's Lipschitz constant and greatly improves stability. SN is commonly paired with the hinge adversarial loss introduced in Geometric GAN [7] and used in [5, 6]. Heusel et al. [8] showed that a two time-scale update rule (TTUR), with separate learning rates for $D$ and $G$, converges to a local Nash equilibrium under mild assumptions. Averaging generator weights over training, popularised by Progressive GAN [12] and analysed by Yazıcı et al. [22], gives smoother and higher-quality samples at almost no cost. BigGAN [11] introduced the *truncation trick*, which samples $z$ from a narrowed distribution to trade diversity for fidelity.

**Evaluation of generative models.** The Inception Score (IS) [9] rewards confident and varied class predictions, but it ignores the real data distribution. The Fréchet Inception Distance (FID) [8] compares Gaussian fits of real and generated feature distributions and has become the standard metric. FID mixes fidelity and diversity into one number, so Kynkäänniemi et al. [10] proposed *improved precision and recall*. These use $k$-nearest-neighbour manifold estimates to measure fidelity (precision) and coverage (recall) separately. To assess usefulness directly, Esteban et al. [13] introduced *train on synthetic, test on real* (TSTR). Ravuri and Vinyals [14] formalised the same idea as the Classification Accuracy Score (CAS) and showed that it can disagree sharply with IS/FID. For example, BigGAN-deep reached state-of-the-art FID, yet its CAS on ImageNet was far below that of a classifier trained on real data.

**GANs for data augmentation.** DAGAN [15] learned a class-agnostic augmentation GAN for low-data meta-learning. Frid-Adar et al. [16] showed that adding GAN-synthesised liver-lesion CT patches to a small medical dataset improved classification sensitivity and specificity. When the GAN itself must be trained on very little data, the discriminator overfits. Adaptive discriminator augmentation (StyleGAN2-ADA) [19] and DiffAugment [20] address this with differentiable augmentations applied to both real and fake samples.

**Alternative generative families and our choice.** Variational autoencoders [17] are stable to train and give a likelihood bound, but on images they tend to produce blurry samples, which is a problem when fine texture defines class identity (e.g. shirt vs. T-shirt). Denoising diffusion models [18] now give the best sample quality and coverage. However, they need hundreds to thousands of network evaluations per sample and much longer training. We had a CPU-only compute budget of about one hour per model and needed to generate tens of thousands of images for the downstream experiments. A conditional GAN was the practical choice: it trains in about an hour on CPU, samples 60,000 images in seconds, and is the model family the lab curriculum focuses on. Fashion-MNIST [21] was chosen as the domain. It is harder than MNIST, still small enough for CPU training, and has visually confusable classes (Shirt / T-shirt / Pullover / Coat), which makes class consistency a meaningful test.

---

## 3. Dataset and Preprocessing

**Fashion-MNIST** [21] contains 70,000 grayscale 28×28 images of clothing items in 10 balanced classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag and Ankle boot. The standard split has 60,000 training images (6,000 per class) and 10,000 test images (1,000 per class). The dataset is downloaded automatically via `torchvision`.

**Preprocessing** (`gan/data.py`):
1. *Padding*: each 28×28 image is zero-padded by 2 pixels on every side to 32×32, so that the generator's three stride-2 upsampling stages ($4\to8\to16\to32$) and the discriminator's three downsampling stages divide evenly.
2. *Scaling*: pixel values are mapped from $[0,255]$ to $[0,1]$ and then normalised as $x' = (x-0.5)/0.5$ to $[-1,1]$, matching the generator's Tanh output range.

No augmentation is used for GAN training. For the evaluation and downstream experiments, the full splits are loaded into memory as tensors with the same transformation. For the low-data experiments, a balanced subset of $N \in \{10, 50, 100, 500\}$ images per class is drawn from the training set without replacement, using a seeded random generator (seed $s \in \{0,1,2\}$). The same subsets are used for the real-only and the real+synthetic runs, so the two can be compared directly. The **test set is never used for training** any model. It serves only as the real reference distribution for FID, precision/recall and diversity, and as the test set for all classifiers.

---

## 4. Methodology

### 4.1 Conditional GAN objective

Let $p_{\text{data}}(x, y)$ be the joint distribution of images and labels, $z \sim \mathcal{N}(0, I_{100})$ a noise vector, and $y$ a class label. The conditional GAN game [1, 3] is

$$\min_G \max_D \; \mathbb{E}_{(x,y)\sim p_{\text{data}}}\big[\log \sigma(D(x,y))\big] + \mathbb{E}_{z\sim p_z,\, y\sim p(y)}\big[\log\big(1-\sigma(D(G(z,y),y))\big)\big],$$

where $D$ outputs an unbounded logit and $\sigma$ is the logistic sigmoid. In practice the two networks are updated alternately with the losses of Section 4.4.

### 4.2 Generator

Both variants use the same generator (`gan/models.py`, width $n_{gf}=32$). The class label is mapped to a learned 100-d embedding $e_G(y)$ that **multiplicatively** modulates the noise:

$$h_0 = z \odot e_G(y).$$

$h_0$ is projected by a fully connected layer to a $128\times4\times4$ tensor and upsampled by three transposed convolutions (kernel 4, stride 2, padding 1). Batch normalisation and ReLU follow every layer except the last, which uses Tanh.

**Table 1.** Generator architecture ($n_{gf}=32$; batch dimension omitted).

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 0 | Label embedding $e_G$: 10 → 100, then $z \odot e_G(y)$ | 100 | 1,000 |
| 1 | Linear 100 → 2048 | 2048 | 206,848 |
| 2 | BatchNorm1d + ReLU, reshape | 128 × 4 × 4 | 4,096 |
| 3 | ConvTranspose2d 128 → 64 (4×4, s2, p1, no bias) | 64 × 8 × 8 | 131,072 |
| 4 | BatchNorm2d + ReLU | 64 × 8 × 8 | 128 |
| 5 | ConvTranspose2d 64 → 32 (4×4, s2, p1, no bias) | 32 × 16 × 16 | 32,768 |
| 6 | BatchNorm2d + ReLU | 32 × 16 × 16 | 64 |
| 7 | ConvTranspose2d 32 → 1 (4×4, s2, p1) | 1 × 32 × 32 | 513 |
| 8 | Tanh | 1 × 32 × 32 | 0 |
| | **Total** | | **376,489** |

### 4.3 Discriminators

Both discriminators share a three-layer convolutional trunk $\phi(\cdot)$: 4×4 convolutions with stride 2, $32\to64\to128$ channels, and LeakyReLU(0.2). The trunk maps a 32×32 input to a $128\times4\times4$ feature map, which is flattened to $\phi(x)\in\mathbb{R}^{2048}$. A linear layer $\psi$ maps it to a scalar. They differ in how the label enters and how they are normalised.

*Baseline (concatenation).* A learned embedding maps the label to a $32\times32$ map, which is concatenated to the image as a second input channel. BatchNorm follows the second and third convolutions, as in DCGAN.

*Improved (projection + SN).* Following Miyato & Koyama [5], the label enters through an inner product with the features:

$$D(x,y) = \psi\big(\phi(x)\big) + e_D(y)^{\top}\phi(x),$$

where $e_D(y)\in\mathbb{R}^{2048}$ is a learned class embedding. Every convolution, the output linear layer and the class embedding are wrapped in spectral normalisation [6]. For each weight matrix $W$, SN uses

$$\bar W = W / \sigma_{\max}(W),$$

where $\sigma_{\max}$ is estimated with one step of power iteration per forward pass. BatchNorm is not used together with SN.

**Table 2.** Discriminator architectures ($n_{df}=32$). SN adds no trainable parameters (its power-iteration vectors are buffers).

| Layer | Output shape | Baseline params | Improved params |
|---|---|---|---|
| Label map (10 → 1024, reshaped to 1×32×32, concatenated) | 2 × 32 × 32 | 10,240 | — |
| Conv 4×4 s2 → 32, LeakyReLU | 32 × 16 × 16 | 1,056 (2 in-ch.) | 544 (SN) |
| Conv 4×4 s2 → 64, [BN], LeakyReLU | 64 × 8 × 8 | 32,832 + 128 (BN) | 32,832 (SN) |
| Conv 4×4 s2 → 128, [BN], LeakyReLU | 128 × 4 × 4 | 131,200 + 256 (BN) | 131,200 (SN) |
| Flatten → Linear 2048 → 1 ($\psi$) | 1 | 2,049 | 2,049 (SN) |
| Projection embedding $e_D$: 10 → 2048 | 1 (added) | — | 20,480 (SN) |
| **Total** | | **177,761** | **187,105** |

### 4.4 Adversarial losses

*Baseline: non-saturating BCE* [1]:

$$\mathcal{L}_D = -\mathbb{E}\big[\log\sigma(D(x,y))\big] - \mathbb{E}\big[\log\big(1-\sigma(D(G(z,y),y))\big)\big], \qquad \mathcal{L}_G = -\mathbb{E}\big[\log\sigma(D(G(z,y),y))\big].$$

When $D$ cannot discriminate at all ($\sigma(D)=0.5$ everywhere), $\mathcal{L}_D = 2\ln 2 \approx 1.386$.

*Improved: hinge loss* [7, 6]:

$$\mathcal{L}_D = \mathbb{E}\big[\max(0,\,1-D(x,y))\big] + \mathbb{E}\big[\max(0,\,1+D(G(z,y),y))\big], \qquad \mathcal{L}_G = -\mathbb{E}\big[D(G(z,y),y)\big].$$

When $D$ outputs 0 for every input, $\mathcal{L}_D = 2$.

### 4.5 Optimisation and generator EMA

Both models use Adam [23] and batch size 128. Each iteration performs one $D$ step on a real batch with its true labels and a fake batch generated with the *same* labels, followed by one $G$ step on a fresh batch with uniformly random labels. The baseline uses DCGAN settings ($\eta_G=\eta_D=2\times10^{-4}$, $\beta=(0.5, 0.999)$). The improved model uses TTUR [8] with $\eta_D = 4\times10^{-4} = 2\eta_G$ and $\beta=(0.0, 0.9)$, as is customary for SN/hinge GANs [5, 6]. Convolution weights are initialised from $\mathcal{N}(0, 0.02)$ and BatchNorm scales from $\mathcal{N}(1, 0.02)$ [2].

For the improved model we additionally keep an exponential moving average of the generator parameters [12, 22], updated after every generator step:

$$\theta_{\text{EMA}} \leftarrow \beta\,\theta_{\text{EMA}} + (1-\beta)\,\theta_G, \qquad \beta = 0.999.$$

BatchNorm running statistics are copied from the live generator. The EMA generator is never trained directly. It is only used for sampling.

**Table 3.** Training configuration (values from `runs/*/history.json`).

| Setting | Baseline | Improved |
|---|---|---|
| Generator | Table 1 ($n_{gf}=32$), 376,489 params | identical |
| Discriminator conditioning | label channel concatenation | projection [5] |
| Normalisation in $D$ | BatchNorm (layers 2–3) | spectral normalisation (all layers) |
| Loss | non-saturating BCE | hinge |
| Learning rates $\eta_G / \eta_D$ | $2\times10^{-4}$ / $2\times10^{-4}$ | $2\times10^{-4}$ / $4\times10^{-4}$ (TTUR) |
| Adam $(\beta_1, \beta_2)$ | (0.5, 0.999) | (0.0, 0.9) |
| Generator EMA | no | yes, decay 0.999 |
| Noise dim. / classes | 100 / 10 | 100 / 10 |
| Epochs / batch size / iterations | 20 / 128 / 9,360 | 20 / 128 / 9,360 |
| Random seed | 42 | 42 |
| Hardware | CPU, 5 threads | CPU, 5 threads |
| Wall-clock training time | 3,723 s (62.1 min) | 3,676 s (61.3 min) |

**Compute constraints.** All work was done on a 16-thread laptop CPU with PyTorch 2.14 (CPU build). The machine has an NVIDIA RTX 2050, but a CUDA build of PyTorch could not be downloaded in the available time. The two GANs were trained in parallel as separate processes with 5 threads each. To keep training to about an hour, the base width of $G$ and $D$ was reduced from the DCGAN default of 64 filters to 32 and training was limited to 20 epochs. Both choices limit the absolute quality reachable here (Section 9).

---

## 5. Evaluation Protocol

### 5.1 Evaluator network

Standard FID and IS use Inception-v3 features from ImageNet. Those features are designed for 299×299 RGB natural images. Applying them to 32×32 grayscale clothing items requires heavy upsampling and channel replication, and the features are not tuned to this domain. We therefore train a domain-specific **evaluator**, the `SmallCNN` classifier (three Conv–BN–ReLU–MaxPool blocks with 32/64/128 channels, followed by Dropout(0.3), Linear 2048→256, ReLU, Dropout(0.3), Linear 256→10; 620,234 parameters). It is trained on the full real training set for 4,000 steps with Adam ($10^{-3}$), cosine learning-rate decay, batch size 128 and random horizontal flips. It reaches **92.53%** accuracy on the real test set. Its 256-d penultimate activations $f(x)$ define the feature space for all distribution metrics, and its softmax $p(y\mid x)$ gives the classifier-based metrics. The same evaluator scores every generator, so the models can be compared with each other. The absolute values, however, are **not comparable with Inception-based FIDs reported in the literature**.

For every generator we sample 10,000 images (1,000 per class, fixed seed). The real reference set is the 10,000-image test set. As a calibration "ideal generator" we score 10,000 real *training* images against the test set with the same code.

### 5.2 Metrics

**Fréchet distance (FID)** [8]. Gaussians $(\mu_r,\Sigma_r)$ and $(\mu_g,\Sigma_g)$ are fitted to real-test and generated features:

$$\text{FID} = \lVert\mu_r-\mu_g\rVert_2^2 + \operatorname{Tr}\!\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big).$$

Lower is better. It is sensitive to both fidelity and diversity.

**Classifier score (CS)**, the Inception-Score analogue [9] computed with the evaluator:

$$\text{CS} = \exp\!\Big(\mathbb{E}_{x}\, D_{\mathrm{KL}}\big(p(y\mid x)\,\Vert\,p(y)\big)\Big),$$

which lies between 1 and 10. Higher values mean confident and class-balanced predictions.

**Class-consistency accuracy.** This is the fraction of generated images that the evaluator assigns to the class the generator was asked to draw, reported overall and per class. It tests whether conditioning works. The natural ceiling is the evaluator's own accuracy on real data (92.53%).

**Improved precision and recall** [10]. 5,000 generated and 5,000 real feature vectors are used, with $k=3$. Let $\text{NN}_k(\phi',\Phi)$ be the $k$-th nearest neighbour of $\phi'$ within set $\Phi$, and define

$$f(\phi,\Phi) = \mathbb{1}\big[\exists\,\phi'\in\Phi:\ \lVert\phi-\phi'\rVert_2 \le \lVert\phi'-\text{NN}_k(\phi',\Phi)\rVert_2\big].$$

Then $\text{Precision} = \frac{1}{|\Phi_g|}\sum_{\phi_g\in\Phi_g} f(\phi_g,\Phi_r)$, the share of generated samples that fall inside the real manifold (fidelity), and $\text{Recall} = \frac{1}{|\Phi_r|}\sum_{\phi_r\in\Phi_r} f(\phi_r,\Phi_g)$, the share of real samples covered by the generated manifold (coverage).

**Intra-class diversity ratio.** For each class $c$ we compute the mean pairwise feature distance $\bar d_c$ over the first 500 samples of that class. The ratio is

$$\text{DivRatio} = \frac{\frac{1}{10}\sum_c \bar d_c^{\,\text{gen}}}{\frac{1}{10}\sum_c \bar d_c^{\,\text{real}}}.$$

A value of 1 means generated classes are as varied as real ones. Values well below 1 indicate (partial) mode collapse. We also report the per-class ratio $\bar d_c^{\,\text{gen}}/\bar d_c^{\,\text{real}}$.

**Memorisation check.** For 1,000 generated images (100 per class) we compute the Euclidean pixel distance to the nearest of the 60,000 training images,

$$d_{\text{NN}}(x) = \min_{x'\in\mathcal{X}_{\text{train}}}\lVert x-x'\rVert_2 \quad (x\in[-1,1]^{1024}).$$

We compare the mean with the same statistic for 1,000 real *test* images, which are by construction not copies of the training set. If the generated value were much smaller than the real one, the generator would be copying training images. We also inspect the three nearest training images for a few samples visually.

### 5.3 Downstream usefulness protocol

All downstream classifiers are a smaller `SmallCNN` (width 16, 288,490 parameters). Each is trained for exactly 2,000 steps with batch size 128, Adam ($10^{-3}$), cosine annealing and random horizontal flips. All are evaluated on the **real** test set and repeated with three seeds (0, 1, 2); we report mean ± standard deviation. Synthetic training sets contain 60,000 images (6,000 per class) sampled with a different seed from the one used in Section 5.1.

- **TRTR**: train on the 60,000 real training images. This is the reference.
- **TSTR** [13, 14]: train on 60,000 synthetic images only, from each of `improved_ema` and `baseline`.
- **Real + synthetic (full)**: all real images plus the 60,000 `improved_ema` images.
- **Low-data**: $N\in\{10,50,100,500\}$ real images per class, trained either alone or together with the 60,000 synthetic images.

Whenever real and synthetic data are combined, **each mini-batch is 50% real and 50% synthetic**, so that a tiny real set is not swamped by the synthetic one. Because the number of steps is fixed, every configuration receives the same amount of computation.

---

## 6. System Implementation and Deployment

The code is organised as a small Python package plus a web application:

```
nndl_research/
 ├─ gan/
 │   ├─ data.py          Fashion-MNIST loading, padding, [-1,1] scaling, balanced subsets
 │   ├─ models.py        Generator, Discriminator (concat | projection, ±SN), SmallCNN
 │   ├─ train_gan.py     training loop, losses, EMA, checkpoints, history.json, sample grids
 │   ├─ evaluate.py      evaluator training, FID / CS / class-acc / P&R / diversity / NN-distance
 │   ├─ downstream.py    TRTR, TSTR, real+synthetic, low-data experiments
 │   └─ make_figures.py  all figures + results_tables.md
 ├─ app/main.py + app/static/ (index.html, app.js, style.css)   web app
 ├─ models/generator.pt  deployed checkpoint (improved variant, EMA weights)
 ├─ results/             metrics.json, downstream.json, evaluator.json, figures/
 └─ Dockerfile, requirements-deploy.txt, DEPLOYMENT.md
```

**Pipeline.** `train_gan.py` (×2 variants) → `evaluate.py` (evaluator + metrics) → `downstream.py` → `make_figures.py`. The batch file `run_pipeline.bat` runs these stages in order.

**Serving architecture.**

```
 ┌──────────────────────────┐   HTTP (same origin)    ┌──────────────────────────────────────────┐
 │ Browser                  │ ─────────────────────>  │ Docker container (python:3.10-slim)      │
 │ index.html / app.js      │   JSON / PNG (base64)   │  uvicorn + FastAPI (app/main.py)         │
 │ - class, seed, truncation│ <─────────────────────  │   ├─ StaticFiles  "/"  → app/static      │
 │ - client-side range check│   ZIP (dataset export)  │   ├─ /api/* endpoints (Pydantic checks)  │
 └──────────────────────────┘                         │   └─ Generator (loaded once, eval mode,  │
                                                      │       CPU, torch.no_grad)  <─ MODEL_PATH │
                                                      │  results/*.json → /api/metrics           │
                                                      └──────────────────────────────────────────┘
```

At start-up the server rebuilds the `Generator` from the checkpoint metadata, loads the EMA weights of the improved model once, and puts the network in `eval()` mode so that BatchNorm uses its stored running statistics. Each request seeds a CPU random generator, draws $z$, optionally applies truncation, and runs one forward pass under `torch.no_grad()`. The output is returned as base64-encoded PNG (upscaled to 128×128 with nearest-neighbour interpolation for display) or as a ZIP archive. No external AI service is called.

**Table 4.** REST API (`app/main.py`).

| Method & path | Purpose | Validated inputs |
|---|---|---|
| `GET /api/health` | liveness and model status (`model_loaded`) | — |
| `GET /api/classes` | list of the 10 class names and indices | — |
| `POST /api/generate` | images of one class | `class_id` 0–9 *or* `class_name`; `num_images` 1–64; `seed` 0–2³¹−1; `truncation` 0.1–2.0 |
| `POST /api/interpolate` | linear latent interpolation between two seeds | `class_id` 0–9; `seed_a`, `seed_b`; `steps` 2–16 |
| `POST /api/generate_all` | grid with one row per class | `per_class` 1–10; `seed`; `truncation` 0.1–2.0 |
| `GET /api/metrics` | offline evaluation results (`metrics.json`, `downstream.json`) | — |
| `GET /api/download` | labelled synthetic dataset as ZIP (`images/*.png` + `labels.csv`, native 32×32) | `class_id` 0–9 or empty for all classes; `num_images` 1–500; `seed` |

**Validation and error handling.** Validation happens at two levels. The JavaScript client checks ranges before sending a request, which gives immediate feedback. The server is authoritative: Pydantic `Field(ge=…, le=…)` and `Query` constraints reject invalid inputs. A custom exception handler turns every error into a uniform `{"error": "<readable message>"}` body. Invalid inputs return **422** (e.g. `num_images` above 64, or an unknown `class_name`, with the list of valid names). Requests that arrive when the checkpoint failed to load return **503**; the server still starts and `/api/health` reports `model_loaded: false`. Unexpected exceptions return **500** with a generic message, and the details are logged on the server only. In the API, truncation multiplies $z$ by the chosen factor and, for factors below 1, additionally clips $z$ to $\pm 2\times$ the factor.

**Deployment.** The `Dockerfile` builds a single image from `python:3.10-slim`. It runs as non-root user uid 1000 (a container-security best practice, also required by Hugging Face Spaces), installs the CPU-only PyTorch wheel and the small dependency list, copies `gan/`, `app/`, `models/` and `results/`, and starts `uvicorn app.main:app --host 0.0.0.0 --port ${PORT}`. The same image runs on Hugging Face Spaces (Docker SDK, free CPU tier, port 7860), on Render.com (which injects `PORT`) or on any Docker host. The deployed checkpoint has 376,489 parameters (about 1.5 MB), so Git LFS is not required. Because frontend and API share an origin, the client uses relative URLs. CORS is nonetheless enabled so that the API can be called from a separately hosted frontend.

**Table 5.** Environment variables.

| Variable | Default (Docker) | Purpose |
|---|---|---|
| `MODEL_PATH` | `/home/user/app/models/generator.pt` | checkpoint to load |
| `DEVICE` | `cpu` | inference device (`cpu` or `cuda`) |
| `PORT` | `7860` | listening port (Render injects its own value at runtime) |

---

## 7. Results

### 7.1 Qualitative results

![Real versus generated samples](results/figures/samples_comparison.png)

**Figure 1.** Real test images (left) and samples from the baseline (middle) and the improved model with EMA (right). Each row is one class (labels on the left) and each panel uses the same noise vectors. Both generators produce recognisable, class-consistent garments.

Both generators produce sharp, clearly class-specific images (Figure 1). Trousers, sneakers, sandals and ankle boots are the most convincing. They have simple, consistent silhouettes, and the generated versions include varied details such as heels, straps and two-tone soles. The generators also produce texture and print variation on T-shirts and pullovers, including logos and patterns. The typical failure cases are blotchy, high-contrast artefacts on some tops (e.g. the first and last T-shirts of the `improved_ema` panel) and some bags whose handles are smeared. The baseline's bags are noticeably more uniform, mostly pale rectangular shapes, which matches its lower bag diversity ratio (0.926 vs. 0.961). Shirts and coats are the least distinct classes for both models; Section 7.4 returns to this.

### 7.2 Training dynamics

![Training progress](results/figures/training_progress.png)

**Figure 2.** Fixed-noise samples from the EMA generator of the improved model after epochs 1, 6, 11 and 20 (row = class).

![Training curves](results/figures/training_curves.png)

**Figure 3.** Left: mean per-epoch discriminator (solid) and generator (dashed) losses. Right: mean raw discriminator logits on real (solid) and generated (dashed) batches.

The EMA samples after epoch 1 are uniformly grey (Figure 2). This is expected rather than a failure: after 468 updates with decay 0.999, about $0.999^{468}\approx 63\%$ of the EMA weights still come from the random initialisation. By epoch 6 the class structure is clear but blurry. By epoch 11 the samples are sharp, and the remaining epochs add finer details.

The two models settle into different regimes (Figure 3 and the training logs). The **baseline** loss quickly stabilises at $\mathcal{L}_D\approx1.02$–$1.04$ and $\mathcal{L}_G\approx1.2$, with mean logits of about $\pm0.62$ (i.e. $\sigma(D)\approx0.65$ on real and $0.35$ on fake). This is a stable, non-saturated equilibrium. The discriminator keeps some advantage, since $\mathcal{L}_D$ stays below the chance value $2\ln2\approx1.386$, but there is no sign of collapse or divergence.

For the **improved** model, $\mathcal{L}_D$ rises monotonically to $1.926$ at epoch 20, close to the value of 2 reached when $D$ outputs 0 on everything. $\mathcal{L}_G$ falls to about $0.03$–$0.06$, and the mean logits on both real and fake data approach zero ($0.03$ and $-0.05$ at epoch 20). The spectrally normalised discriminator is therefore almost unable to separate real from generated samples. This needs careful interpretation. It is consistent with the generator matching the data distribution as well as a Lipschitz-constrained discriminator of this size can detect. It could also mean that the SN discriminator with only 32 base filters is *under-capacity* and gives the generator only a weak learning signal late in training. The loss curves cannot separate these two explanations. However, the fixed-noise samples kept improving between epochs 11 and 20, and the final FID is clearly better than the baseline's (Section 7.3). So the generator still received a useful gradient signal. A wider discriminator, or tracking FID over training, would be needed to settle the question.

### 7.3 Quantitative quality and diversity

**Table 6.** Quality and diversity metrics in the evaluator feature space (10,000 generated images, 1,000 per class). The `real reference` row compares 10,000 real training images against the test set.

| Model | FID ↓ | Classifier score ↑ | Class acc. ↑ | Precision ↑ | Recall ↑ | Diversity ratio (→1) | Mean NN dist. to train |
|---|---|---|---|---|---|---|---|
| Real reference | 1.13 | 8.40 | 0.925 | 0.881 | 0.873 | 1.000 | 7.15 |
| Baseline | 13.80 | 8.05 | 0.915 | 0.882 | 0.645 | 0.931 | 7.92 |
| Improved (raw $G$) | 9.73 | 8.16 | 0.913 | 0.864 | 0.682 | 0.957 | 7.89 |
| Improved + EMA | **7.90** | **8.24** | 0.913 | **0.886** | **0.691** | **0.959** | 7.47 |

![Quality metrics](results/figures/quality_metrics.png)

**Figure 4.** Metrics from Table 6. Dotted lines show the real-data reference values.

The improved training recipe reduces FID by 30% (13.80 → 9.73) with the same generator architecture. EMA weight averaging alone reduces it by another 19% (9.73 → 7.90), at no training cost. The decomposition into precision and recall shows where the gain comes from. **Precision is essentially unchanged** (0.882 / 0.864 / 0.886) and equal to the real reference (0.881). In other words, almost every generated sample from every model lies within the real data manifold, so both GANs make realistic images. The gap is in **coverage**: recall rises from 0.645 to 0.682 and 0.691, and the diversity ratio rises from 0.931 to 0.957 and 0.959. The improved model captures more of the real variability. Recall nevertheless remains well below the real reference of 0.873, so about 30% of real samples lie in regions the generators do not reach. **Mode coverage is still incomplete** for all models.

EMA improves precision more than recall (+0.022 vs. +0.009). This fits its role of averaging out the high-frequency oscillations of the generator iterate. The classifier score follows the same ranking (8.05 < 8.16 < 8.24, real 8.40). Class-consistency accuracy is about 91.3–91.5% for all models, only about one point below the evaluator's own accuracy on real test images (92.5%). Conditioning therefore works: generated images are about as recognisable as their requested class as real images are.

### 7.4 Per-class analysis

![Per-class quality](results/figures/per_class.png)

**Figure 5.** Per-class class-consistency accuracy (blue) and diversity ratio (orange) of the improved + EMA generator.

**Table 7.** Per-class class-consistency accuracy and diversity ratio.

| Class | Acc. baseline | Acc. improved | Acc. improved+EMA | Div. baseline | Div. improved+EMA |
|---|---|---|---|---|---|
| T-shirt/top | 0.886 | 0.858 | 0.917 | 0.848 | 0.920 |
| Trouser | 0.997 | 0.996 | 0.998 | 0.943 | 0.925 |
| Pullover | 0.881 | 0.871 | 0.921 | 0.866 | 0.932 |
| Dress | 0.928 | 0.898 | 0.905 | 0.959 | 0.956 |
| Coat | 0.784 | 0.861 | 0.775 | 1.000 | 1.032 |
| Sandal | 0.976 | 0.960 | 0.944 | 0.945 | 1.008 |
| Shirt | 0.785 | 0.726 | 0.715 | 0.887 | 0.928 |
| Sneaker | 0.961 | 0.972 | 0.969 | 0.972 | 0.998 |
| Bag | 0.975 | 0.992 | 0.990 | 0.926 | 0.961 |
| Ankle boot | 0.981 | 0.995 | 0.996 | 0.993 | 0.932 |

Classes with a distinctive shape (Trouser, Bag, Ankle boot, Sneaker) are generated with ≥96% class consistency by all models. The difficult classes are **Shirt** (0.715–0.785) and **Coat** (0.775–0.861). These are the upper-body garments that differ from T-shirts, pullovers and coats mainly in small details such as collars, buttons, zips and sleeve length, and they are also the classes most often confused in Fashion-MNIST classification in general. A low score here therefore reflects both generator ambiguity and evaluator ambiguity, and the two cannot be separated with our data. The baseline's diversity deficit is concentrated in T-shirt/top (0.848) and Pullover (0.866), where the improved model gains most (0.920 and 0.932). Two classes of the EMA model have ratios slightly above 1 (Coat 1.032, Sandal 1.008). A ratio above 1 does not necessarily indicate better diversity. Some of the extra spread probably comes from artefacts and off-manifold samples, which is consistent with Coat also having low class consistency.

### 7.5 Memorisation check

![Nearest neighbours](results/figures/nearest_neighbours.png)

**Figure 6.** Generated samples from the improved + EMA model (left column, one per class) and their three nearest training images in pixel space.

The mean nearest-neighbour pixel distance from generated images to the training set is 7.47–7.92 (Table 6). That is *larger* than the distance from real test images to the training set (7.15). If the generators were reproducing training images, the generated distance would be much smaller than the real one. We find no such evidence. Figure 6 confirms this visually. The nearest training images share pose, silhouette and brightness with the generated sample but differ in details such as print, strap layout and handle shape, so the generator recombines features rather than copying. Two cases are informative. The generated Pullover sample (row 3) is a dark, irregularly textured garment whose nearest pixel-space neighbours are dark items of *other* classes, which shows that pixel distance measures appearance and not semantics. The generated Shirt (row 7) has T-shirt-like neighbours, which illustrates the Shirt/T-shirt ambiguity from Section 7.4. The EMA model has the smallest NN distance of the three (7.47). This is probably because its samples are smoother and closer to typical training images. It is still above the real-data reference. This check is not a formal privacy guarantee (Section 9).

### 7.6 Downstream usefulness

**Table 8.** Downstream classification accuracy on the real Fashion-MNIST test set (SmallCNN width 16, 2,000 steps, mean ± std over 3 seeds). Synthetic sets contain 60,000 images; mixed runs use 50/50 real/synthetic batches.

| Setting | Real images / class | Synthetic source | Accuracy (%) |
|---|---|---|---|
| TRTR (real only) | 6000 | — | 90.46 ± 0.16 |
| TSTR (synthetic only) | 0 | improved + EMA | 86.09 ± 0.18 |
| TSTR (synthetic only) | 0 | baseline | **86.81 ± 0.13** |
| Real + synthetic (full) | 6000 | improved + EMA | 89.49 ± 0.17 |
| Low-data, real only | 10 | — | 73.64 ± 0.61 |
| Low-data, real + synthetic | 10 | improved + EMA | **86.11 ± 0.19** (+12.47) |
| Low-data, real only | 50 | — | 81.82 ± 0.36 |
| Low-data, real + synthetic | 50 | improved + EMA | **86.67 ± 0.18** (+4.85) |
| Low-data, real only | 100 | — | 84.63 ± 0.25 |
| Low-data, real + synthetic | 100 | improved + EMA | **87.21 ± 0.16** (+2.58) |
| Low-data, real only | 500 | — | 88.45 ± 0.10 |
| Low-data, real + synthetic | 500 | improved + EMA | **88.66 ± 0.05** (+0.21) |

![Downstream results](results/figures/downstream.png)

**Figure 7.** Left: low-data augmentation, test accuracy against the number of real images per class (log scale), with and without 60,000 synthetic images (error bars: std over 3 seeds). Right: accuracy with full-size training sets.

**Synthetic data alone carries most of the class information.** A classifier that has never seen a real image reaches 86.09% (`improved_ema`) or 86.81% (`baseline`) on the real test set. That is 95.2% and 96.0% of the TRTR accuracy (90.46%). The remaining gap of 3.7–4.4 points measures what the synthetic distribution is missing, which is consistent with the recall deficit in Section 7.3.

**The model with the better FID is not the better training-data source.** The baseline has a clearly worse FID (13.80 vs. 7.90) and lower recall, yet its TSTR accuracy is 0.72 points *higher*. The gap is small, but with standard deviations of 0.13–0.18 over three seeds it is consistent: all three baseline runs (86.91, 86.62, 86.89) beat all three `improved_ema` runs (86.05, 85.89, 86.32).

**Augmentation helps most when real data is scarce.** With 10 real images per class, adding synthetic data raises accuracy from 73.64% to 86.11% (+12.5 points) and reduces the standard deviation across seeds by a factor of about three. The gain shrinks as real data grows: +4.9 points at 50, +2.6 at 100 and +0.2 at 500 per class. With the full real set, adding synthetic data *lowers* accuracy by about one point (90.46% → 89.49%). With synthetic data the accuracy curve is almost flat (86.1–88.7% over a 50× range of $N$), so performance in this regime is dominated by the synthetic data rather than by the real subset. **These low-data gains are an optimistic upper bound.** The generator was trained on all 60,000 real training images (Section 9).

### 7.7 Latent space: interpolation and truncation

![Latent interpolation](results/figures/interpolation.png)

**Figure 8.** Linear interpolation between two fixed noise vectors $z_a$ and $z_b$ (columns), applied with every class label (rows), using the improved + EMA generator.

![Truncation](results/figures/truncation.png)

**Figure 9.** The same 10 noise vectors for class T-shirt/top, scaled by 0.25, 0.5, 1.0 and 1.5 (rows; pure scaling without clipping).

Linear interpolation in $z$ produces smooth, gradual transitions for every class (Figure 8). Examples are a pullover that becomes darker and more patterned, a sandal that changes from high-heeled to flat, and a coat that changes from dark and detailed to pale and plain. There are no abrupt jumps or invalid intermediate images. A smooth latent space is further evidence that the generator has learned a continuous model of the data rather than a lookup table of training images. Because the label modulates $z$ multiplicatively ($z\odot e_G(y)$), the same $z$ does *not* produce a consistent style across classes. Each class row varies different attributes along the same path, so style and class are entangled in this conditioning scheme.

Truncation behaves differently from BigGAN [11] (Figure 9). Moderate shrinking (0.5) gives cleaner, simpler and more uniform images. Expansion (1.5) adds high-contrast artefacts, as expected. Strong shrinking (0.25), however, *degrades* the samples into narrow, faint and distorted shapes instead of producing prototypical T-shirts. We attribute this to the multiplicative conditioning: scaling $z$ also scales $z\odot e_G(y)$, so at small scales both the class signal and the input magnitude to the first linear layer shrink far below anything seen during training. Truncation therefore offers a useful fidelity–diversity knob only in a narrow range around 0.5–1.0 for this architecture. The deployed application allows values from 0.1 to 2.0 and combines scaling with clipping.

---

## 8. Discussion

**RQ1: Quality.** Both conditional GANs generate realistic, class-consistent images. Precision (0.86–0.89) is at the level of real data (0.88), and class-consistency accuracy (91.3–91.5%) is within about one point of the evaluator's accuracy on real data. The improved recipe (spectral normalisation, projection discriminator, hinge loss, TTUR) lowers FID from 13.80 to 9.73, and generator EMA lowers it further to 7.90. EMA gives the largest gain relative to its cost and should be used by default. Absolute quality is still limited by resolution and model size. Visible artefacts remain on textured tops, and the generated distribution is clearly distinguishable from real data in feature space (FID 7.90 vs. 1.13).

**RQ2: Diversity.** Neither generator collapses. The diversity ratios are 0.93–0.96, and every class shows clear within-class variation. The improved model covers more of the real distribution (recall 0.691 vs. 0.645, diversity ratio 0.959 vs. 0.931), and its FID gain comes mostly from this extra coverage rather than from higher per-sample fidelity. Coverage is still the main weakness: about 31% of real test samples are not covered by the generated manifold, compared with 13% for real data. The memorisation check found generated images to be no closer to the training set than unseen real images are. Nearest-neighbour inspection and latent interpolation both indicate novel combinations rather than copies.

**RQ3: Usefulness.** Synthetic data is useful but not a full substitute for real data. Training only on synthetic images recovers about 95–96% of real-data accuracy. In scarce-data regimes, synthetic augmentation gives large gains (+12.5 points at 10 images per class), but this result must be read with the leakage caveat below. When real data is plentiful, mixing in an equal share of synthetic data costs about one point. Each batch then draws half its samples from an imperfect distribution, and this distribution shift outweighs the regularisation benefit. A smaller synthetic proportion, or synthetic pre-training followed by real fine-tuning, would probably avoid this penalty.

**The FID–utility paradox.** The most instructive result is that the baseline, with a 75% higher FID, yields the *better* TSTR classifier. This agrees with Ravuri and Vinyals [14], who found that sample-quality metrics do not reliably predict a generator's value as a training-data source. Several mechanisms are plausible, and we cannot distinguish between them with our data. (i) TSTR rewards samples that populate the *decision boundaries* between classes. FID rewards matching the first two moments of the feature distribution. The two need not agree. (ii) The baseline's noisier and more artefact-rich samples may act as a regulariser, similar to data augmentation, and make the classifier more robust to real test variation. (iii) The baseline has slightly higher class consistency on the hard Shirt class (0.785 vs. 0.715), which is exactly where classification errors concentrate. Cleaner but more ambiguous shirts from the EMA model may teach a worse Shirt/T-shirt boundary. The difference itself is small (0.7 points), so it does not show that the baseline is a generally better generator. It does show that **model selection for synthetic-data generation should use a downstream metric such as TSTR/CAS, not FID alone**.

---

## 9. Limitations and Ethical Considerations

**Information leakage in the low-data experiments (most important).** The GAN was trained on all 60,000 real training images. In the low-data experiments, the "10 real images per class + synthetic" classifier therefore indirectly receives information from the full training set through the synthetic images. The +12.5-point gain is thus an **optimistic upper bound** on the benefit of GAN augmentation. It is *not* evidence that a GAN trained on only 10 images per class would help. The near-flat accuracy curve with synthetic data (Figure 7) reflects exactly this: the synthetic data dominates and already encodes the full dataset. A fair protocol would train a separate GAN on each real subset. Training GANs on 100–5,000 images is itself difficult because the discriminator overfits, so such a study would need data-efficient methods such as ADA [19] or DiffAugment [20]. We leave this for future work. The TSTR and full-data results are not affected by this caveat.

**Evaluation choices.** Our FID, precision/recall and diversity metrics use a 256-d feature space from a small domain-specific CNN. They are internally consistent across our models but **not comparable with Inception-based FID values** in the literature, and they inherit the evaluator's blind spots, such as its Shirt/T-shirt confusions. FID was computed from 10,000 samples per model with one sampling seed, and no confidence intervals were computed for the quality metrics. There was no human perceptual evaluation. The memorisation test uses pixel-space $L_2$ distance on 1,000 samples. It detects near-copies but not partial or semantic memorisation, and it is not a formal privacy guarantee such as differential privacy.

**Experimental scope.** We studied a single dataset at low resolution (32×32, grayscale), so the results may not transfer to colour, high-resolution or long-tailed domains. Because of the CPU-only budget, we used reduced widths (32 instead of 64 filters), 20 epochs, and **one training seed per GAN variant**. The quality differences between the variants are large relative to typical seed-to-seed variation, but the 0.7-point TSTR difference between generators is based on a single trained generator per variant (the three seeds vary only the downstream classifier). The two variants differ in four ways at once (SN, projection, hinge, TTUR). We did not ablate these individually except for EMA, so we cannot attribute the gain to a specific component. Training was stopped after a fixed number of epochs, without FID-based checkpoint selection. The downstream classifier is small and trained for a fixed 2,000 steps, which may favour some data sources over others.

**Ethics.** Synthetic data is often presented as privacy-preserving, but GANs *can* memorise and leak training examples, particularly with small datasets or overfitted discriminators. Synthetic data should therefore not be treated as anonymised by default. Memorisation audits like ours, or formal guarantees such as differentially private training, are required before synthetic data derived from sensitive records (e.g. medical images) is shared. Synthetic training data can also inherit and amplify dataset biases. In our results the generator under-covers parts of the distribution (recall 0.69), and a downstream model trained on such data may perform worse on exactly those under-represented regions. For this domain (catalogue images of clothing with no personal data) the misuse risk is low. The same techniques at higher resolution can, however, be used to create deceptive imagery, and synthetic samples should be clearly labelled as synthetic. The application's dataset export does this: the archive is named `synthetic_…zip`.

---

## 10. Conclusion and Future Work

We built and evaluated a complete GAN-based synthetic data pipeline for Fashion-MNIST: two conditional GANs, a domain-specific evaluation suite, a downstream utility study, and a deployable web service. Established stabilisation techniques (spectral normalisation, projection discriminator, hinge loss, TTUR) and generator weight averaging reduced FID from 13.80 to 7.90. Most of the gain came from better coverage of the data distribution rather than from higher per-sample fidelity, and recall remained clearly below that of real data. The generated images are class-consistent and show no evidence of memorisation. A classifier trained purely on synthetic images reaches 95–96% of real-data accuracy, and synthetic augmentation helps substantially in low-data regimes, with the important caveat that our GAN had seen the full dataset. FID did not predict downstream usefulness: the generator with the worse FID gave the better TSTR classifier. The practical lesson is that synthetic-data generators should be selected and reported using downstream task metrics in addition to perceptual-quality metrics.

**Future work.**
1. A leakage-free low-data protocol that trains the GAN only on the same $N$ images per class, using ADA [19] or DiffAugment [20].
2. GPU training at full width (64 filters) for more epochs, with several seeds per variant and FID-based checkpoint selection.
3. A component ablation (SN, projection, hinge, TTUR individually).
4. Better mixing strategies: tuning the real/synthetic ratio, synthetic pre-training followed by real fine-tuning, and class-targeted generation for the hard Shirt/Coat classes or for rebalancing imbalanced datasets.
5. A comparison with a conditional diffusion model [18] at equal compute.
6. Extension to colour, higher-resolution or medical datasets, together with differentially private GAN training for privacy-sensitive use cases.

---

## References

[1] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio. Generative adversarial nets. In *Advances in Neural Information Processing Systems (NeurIPS)* 27, 2014.

[2] A. Radford, L. Metz, and S. Chintala. Unsupervised representation learning with deep convolutional generative adversarial networks. In *International Conference on Learning Representations (ICLR)*, 2016.

[3] M. Mirza and S. Osindero. Conditional generative adversarial nets. *arXiv preprint arXiv:1411.1784*, 2014.

[4] A. Odena, C. Olah, and J. Shlens. Conditional image synthesis with auxiliary classifier GANs. In *International Conference on Machine Learning (ICML)*, 2017.

[5] T. Miyato and M. Koyama. cGANs with projection discriminator. In *International Conference on Learning Representations (ICLR)*, 2018.

[6] T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida. Spectral normalization for generative adversarial networks. In *International Conference on Learning Representations (ICLR)*, 2018.

[7] J. H. Lim and J. C. Ye. Geometric GAN. *arXiv preprint arXiv:1705.02894*, 2017.

[8] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. In *Advances in Neural Information Processing Systems (NeurIPS)* 30, 2017.

[9] T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen. Improved techniques for training GANs. In *Advances in Neural Information Processing Systems (NeurIPS)* 29, 2016.

[10] T. Kynkäänniemi, T. Karras, S. Laine, J. Lehtinen, and T. Aila. Improved precision and recall metric for assessing generative models. In *Advances in Neural Information Processing Systems (NeurIPS)* 32, 2019.

[11] A. Brock, J. Donahue, and K. Simonyan. Large scale GAN training for high fidelity natural image synthesis. In *International Conference on Learning Representations (ICLR)*, 2019.

[12] T. Karras, T. Aila, S. Laine, and J. Lehtinen. Progressive growing of GANs for improved quality, stability, and variation. In *International Conference on Learning Representations (ICLR)*, 2018.

[13] C. Esteban, S. L. Hyland, and G. Rätsch. Real-valued (medical) time series generation with recurrent conditional GANs. *arXiv preprint arXiv:1706.02633*, 2017.

[14] S. Ravuri and O. Vinyals. Classification accuracy score for conditional generative models. In *Advances in Neural Information Processing Systems (NeurIPS)* 32, 2019.

[15] A. Antoniou, A. Storkey, and H. Edwards. Data augmentation generative adversarial networks. *arXiv preprint arXiv:1711.04340*, 2017.

[16] M. Frid-Adar, E. Klang, M. Amitai, J. Goldberger, and H. Greenspan. Synthetic data augmentation using GAN for improved liver lesion classification. In *IEEE International Symposium on Biomedical Imaging (ISBI)*, pp. 289–293, 2018.

[17] D. P. Kingma and M. Welling. Auto-encoding variational Bayes. In *International Conference on Learning Representations (ICLR)*, 2014.

[18] J. Ho, A. Jain, and P. Abbeel. Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems (NeurIPS)* 33, 2020.

[19] T. Karras, M. Aittala, J. Hellsten, S. Laine, J. Lehtinen, and T. Aila. Training generative adversarial networks with limited data. In *Advances in Neural Information Processing Systems (NeurIPS)* 33, 2020.

[20] S. Zhao, Z. Liu, J. Lin, J.-Y. Zhu, and S. Han. Differentiable augmentation for data-efficient GAN training. In *Advances in Neural Information Processing Systems (NeurIPS)* 33, 2020.

[21] H. Xiao, K. Rasul, and R. Vollgraf. Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. *arXiv preprint arXiv:1708.07747*, 2017.

[22] Y. Yazıcı, C.-S. Foo, S. Winkler, K.-H. Yap, G. Piliouras, and V. Chandrasekhar. The unusual effectiveness of averaging in GAN training. In *International Conference on Learning Representations (ICLR)*, 2019.

[23] D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*, 2015.
