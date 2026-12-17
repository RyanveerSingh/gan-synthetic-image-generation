# VIVA GUIDE: GAN-Based Synthetic Image Data Generation

> Neural Networks and Deep Learning Lab. Every line number below was checked against the code as it is now. **Do not edit the code before the viva** or the line numbers will shift. If you must change something, re-check the numbers afterwards.

---

## 0. Contents
1. Elevator pitch, architecture, workflow, headline results
2. Rubric A–G: what to show, demo scripts and likely questions
3. AI/ML concept cheat-sheet
4. Live modification and debugging drills (22 drills)
5. 25 rapid-fire Q&A
6. Pre-viva checklist

---

## 1. Elevator pitch, architecture, workflow

### 1.1 30-second pitch (say it out loud)
> "We built a complete pipeline that generates **labelled synthetic images** using a **conditional GAN**. Our domain is **Fashion-MNIST**: 10 clothing classes, padded to 32×32 and scaled to [-1, 1]. We trained two GANs. The first is a **DCGAN-style baseline** with BCE loss. The second is an **improved** model with **spectral normalisation, hinge loss, a projection discriminator, TTUR learning rates and an EMA generator**. We measured three things. Quality: FID dropped from **13.8 to 7.9**. Diversity: recall went from **0.65 to 0.69** and the diversity ratio from **0.93 to 0.96**. Usefulness: a classifier trained **only on synthetic images** reaches **86%** on the real test set, against **90.5%** with real data. With only 10 real images per class, adding synthetic data raises accuracy from **73.6% to 86.1%**. That gain is an optimistic upper bound, because the GAN itself saw all 60k images. The trained generator is served by a **FastAPI** backend with a plain HTML/JS frontend in one **Docker** container that we deploy on **Hugging Face Spaces**."

### 1.2 Architecture (ASCII)
```
                       OFFLINE RESEARCH PIPELINE (run_pipeline.bat)
 ┌─────────────┐   ┌────────────────────┐   ┌──────────────────┐   ┌──────────────────┐
 │ gan/data.py │──▶│ gan/train_gan.py   │──▶│ gan/evaluate.py  │──▶│ gan/downstream.py│
 │ FashionMNIST│   │ cGAN training      │   │ evaluator CNN →  │   │ TRTR / TSTR /    │
 │ pad→32, [-1,1]│ │ baseline/improved  │   │ FID, P/R, CS,    │   │ low-data augment │
 └─────────────┘   │ → runs/*/G.pt,     │   │ diversity, NN    │   │ → downstream.json│
        ▲          │   G_ema.pt, D.pt   │   │ → metrics.json   │   └────────┬─────────┘
 gan/models.py     └─────────┬──────────┘   └────────┬─────────┘            │
 (Generator, Discriminator,  │ copy G_ema.pt          │      gan/make_figures.py → results/figures, results_tables.md
  SmallCNN)                  ▼                        ▼                     ▼
                     models/generator.pt        results/*.json  ◀──────────┘
                             │                        │
 ════════════════════════════╪════════════════════════╪═══ ONE DOCKER CONTAINER (HF Space, port 7860) ═══
                             ▼                        ▼
  Browser                ┌───────────────────────────────────────────────┐
 ┌──────────────┐  HTTP  │ uvicorn (ASGI server)                         │
 │ index.html   │──────▶ │  FastAPI app  (app/main.py)                   │
 │ style.css    │ JSON   │   /api/health /api/classes /api/generate      │
 │ app.js fetch │◀────── │   /api/interpolate /api/generate_all          │
 └──────────────┘        │   /api/metrics  /api/download (zip)           │
                         │   "/" → StaticFiles (serves the frontend)     │
                         │  Generator G in RAM, eval(), CPU, no_grad     │
                         └───────────────────────────────────────────────┘
   No database (stateless: seed → images is deterministic; results are JSON files)
   No external AI API (model runs in-process)
```

### 1.3 End-to-end workflow

**Training pipeline** (`run_pipeline.bat`, lines 74–80):
1. `gan.train_gan --variant baseline --epochs 20` produces `runs/baseline/G.pt, D.pt, history.json, samples/`.
2. `gan.train_gan --variant improved --epochs 20` produces the same files plus `G_ema.pt`.
3. `gan.evaluate` trains or loads the evaluator CNN (`runs/evaluator.pt`), then evaluates every `runs/*/G*.pt` and writes `results/metrics.json`.
4. `gan.downstream --part all --seeds 3` runs the classifier experiments and writes `results/downstream.json`.
5. `gan.make_figures` writes `results/figures/*.png` and `results/results_tables.md`.
6. `copy runs\improved\G_ema.pt models\generator.pt` gives the web app its model.

**Web request path** (Generate button): browser form → `app.js` validation → `fetch POST /api/generate` (JSON) → uvicorn → FastAPI → Pydantic `GenerateRequest` validation → `generate()` → `sample_noise()` → `run_generator()` → `G.forward()` → uint8 → PNG (Pillow) → base64 data URI → JSON → `app.js` creates `<img src="data:image/png;base64,...">`. Full trace in §2.D.4.

### 1.4 Run facts
- Data: Fashion-MNIST, 60k train / 10k test, 28→32 padding, [-1, 1].
- Hardware: **CPU only**. PyTorch 2.x CPU build. The RTX 2050 could not be used because the CUDA PyTorch wheel could not be downloaded. The code picks CUDA automatically if it is available (`train_gan.py` line 74).
- Shared settings: `ngf=ndf=32`, 20 epochs, batch 128, seed 42, about 61 min per variant (`OMP_NUM_THREADS=5`), about 184 s per epoch, 468 iterations per epoch (60000/128 with `drop_last`).
- Generator size: **376,489 params** (about 1.5 MB file). D projection: 187,105 params. D concat: 177,761 params.

| | Baseline | Improved |
|---|---|---|
| Loss | non-saturating BCE | hinge |
| D conditioning | label → learned 32×32 map, concatenated as a 2nd channel | projection (inner product with a class embedding) |
| D normalisation | BatchNorm | spectral norm |
| lr G / lr D | 2e-4 / 2e-4 | 2e-4 / 4e-4 (TTUR) |
| Adam betas | (0.5, 0.999) | (0.0, 0.9) |
| EMA of G | no | yes, decay 0.999 |

### 1.5 Headline results
| Model | FID ↓ | Precision ↑ | Recall ↑ | Diversity ratio (→1) | Class acc | Classifier score | NN dist→train |
|---|---|---|---|---|---|---|---|
| Real reference (10k train vs test) | 1.13 | 0.881 | 0.873 | 1.000 | 0.925 | 8.40 | 7.15 |
| Baseline | 13.80 | 0.882 | 0.645 | 0.931 | 0.915 | 8.05 | 7.92 |
| Improved (raw G) | 9.73 | 0.864 | 0.682 | 0.957 | 0.913 | 8.16 | 7.89 |
| **Improved + EMA (served)** | **7.90** | **0.886** | **0.691** | **0.959** | 0.913 | **8.24** | 7.47 |

The FID here uses 256-d features from **our own evaluator CNN** (92.53% test accuracy), not Inception-v3. It is **not comparable to published FIDs**.

| Downstream (SmallCNN width 16, 2000 steps, 3 seeds, real test set) | Accuracy |
|---|---|
| TRTR (60k real) | **90.46 ± 0.16%** |
| TSTR (60k synthetic, improved_ema) | 86.09 ± 0.18% |
| TSTR (60k synthetic, baseline) | **86.81 ± 0.13%** (better despite worse FID) |
| Real (full) + synthetic | 89.49% (−1.0) |
| 10 / class: real → real + synth | 73.64 → **86.11** (+12.5) |
| 50 / class | 81.82 → 86.67 |
| 100 / class | 84.63 → 87.21 |
| 500 / class | 88.45 → 88.66 |

**Caveat.** The GAN was trained on all 60k real images. The low-data gains are therefore an **optimistic upper bound**: the synthetic images leak information from data the "low-data" classifier is not supposed to have.

---

## 2. Rubric sections

### A. Project Functionality (1 mark, team)
**Show:** one complete interaction, end to end, and that the AI is really running.

**Demo script (about 2 min):**
1. Double-click `run_app.bat`. It starts `.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. The console prints `[app] loaded generator from ...models\generator.pt (variant=improved, device=cpu)`. Alternatively, open the deployed Space URL.
2. Open `http://localhost:8000`. The header badge reads **"Model loaded (improved, cpu)"**. It is filled from `GET /api/health`.
3. Section 1: class **7 - Sneaker** (the default), slider **16**, seed **42**, truncation **1.00**, then click **Generate**. 16 sneakers appear, with the info line `16 x "Sneaker" | seed 42 | truncation 1 | ~20 ms`.
4. Click **Generate** again. You get identical images, because the same seed gives the same z (determinism).
5. Click **Random**, then **Generate**. New images appear.
6. Move truncation to **0.3** and generate. The images become cleaner but very similar. Move it to **1.8**: more variety, more artefacts.
7. Click **Generate all classes**. You get a 10×10 grid, one row per class, which shows that the conditioning works.
8. Section 2: Interpolate with seeds 1→2 and 8 steps. The transition is smooth, which shows a continuous latent space and no memorisation.
9. Section 3: Download, All classes, 100 images. You get a zip with `images/00000_label0_T-shirt-top.png` and `labels.csv`. **This is the "synthetic dataset" deliverable.**
10. Section 4: the metrics tables, read from `results/metrics.json` and `downstream.json`.

**Input → processing → output:** the input is class, count, seed and truncation. Processing: seed → z ~ N(0, I)·truncation, label → embedding, then a Generator forward pass on CPU. The output is 32×32 images, upscaled to 128×128 PNG and returned as base64.

**Q: "How do we know it's really the model and not stored images?"**
A: "Every request runs `G(z, labels)` live. Change the seed or truncation and you get new images that have never existed. The server only holds `generator.pt`, which is weights, not images. The time_ms value shown is the forward pass."

**Q: "Why does pressing Generate twice give the same images?"**
A: "After each call app.js writes `seed_used` back into the seed box (app.js line 153), so you can reproduce the result. Clear the field or press Random to get fresh images."

### B. Web Interface (1 mark, team)
**Show:** the inputs (select, sliders, number fields), the outputs (image grid and info line), errors, and the API link.

**Inputs/outputs:** `index.html` lines 45–70 hold the form (`#class-select`, `#num-images` range 1–64, `#seed`, `#truncation` 0.1–2.0). Outputs go to `#gen-output` (individual `<img>`), `#all-output` (grid), `#gen-info`, and `#gen-error` (red box).

**Frontend↔backend:** `app.js` `postJSON()` (lines 23–30) uses `fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)})`. The URLs are **relative** (`/api/generate`), so the same page works on localhost and on the Space. `handleResponse()` (lines 36–45) parses the JSON. If `!res.ok` it throws `data.error`.

**Error handling, demonstrated live:**
| What to do | Where it is caught | Message |
|---|---|---|
| Type seed `-5` and click Generate | client side, `checkInt` (app.js 135–138) | "Seed must be between 0 and 2147483647." |
| Type seed `1.5` | `readOptionalInt` returns NaN (app.js 48–53) | "Seed must be a whole number." |
| Download with 1000 images | client side (app.js 209) | "Number of images must be between 1 and 500." |
| Bypass the UI: in `/docs`, POST `{"class_id":7,"num_images":1000}` | server: Pydantic `le=MAX_IMAGES` → `validation_error_handler` (main.py 120–132) | 422 `{"error":"Invalid input - num_images: Input should be less than or equal to 64"}` |
| `/docs`: `{"class_name":"Sneakerz"}` | `resolve_class` (main.py 188) | 422 "Unknown class_name 'Sneakerz'. Valid names: ..." |
| Invalid JSON body | `json_invalid` branch (main.py 125–127) | "request body is not valid JSON" |
| Model file missing | `require_model()` (main.py 174–177) | 503 "Model not loaded (...). Check MODEL_PATH." |
| Server stopped | `fetch` throws a network error, caught in `withLoading` (app.js 69–70) | "Failed to fetch". The header reads "Server unreachable" |
| Unexpected exception | `unexpected_error_handler` (main.py 141–145) | 500 "Internal server error: ValueError" (no stack trace leaks) |

The forms carry `novalidate` (index.html lines 45, 86, 107). The browser's built-in validation is turned off on purpose, so **our** JS checks and messages run.

**Q: "Why validate twice?"**
A: "Client-side checks give instant feedback. Server-side checks are the real security boundary, because anyone can call the API with curl and skip our JavaScript."

**Q: "Why plain JS and no React?"**
A: "It's a single page with four forms. No build step, no node_modules, and FastAPI serves it directly."

### C. Deployment (1 mark, team)
**Say:** "One Docker container on Render.com (free web service, built from our GitHub repo's Dockerfile; Hugging Face Docker Spaces now need a paid PRO plan, so we chose Render). That one container hosts **both** the frontend and the backend. FastAPI serves the static files at `/` and the API at `/api/*`."

- **Dockerfile**: `python:3.10-slim` (line 4). Creates non-root user uid 1000 for security (lines 7–8). Env vars `MODEL_PATH=/home/user/app/models/generator.pt`, `DEVICE=cpu`, `PORT=7860` (lines 12–14). Installs the **CPU-only torch wheel** (lines 19–20, after first upgrading pip; about 200 MB instead of about 2 GB), then `requirements-deploy.txt` (fastapi, uvicorn[standard], pydantic≥2, pillow, numpy). Copies `gan/ app/ models/ results/` (lines 27–30). Runs `CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}` (line 35).
- **`README_SPACE.md`** is the YAML header (`sdk: docker`, `app_port: 7860`) and becomes the Space's README.md if deploying to HF (not used on Render; `render.yaml` describes the Render service instead).
- **`.dockerignore`** excludes `data/ runs/ .venv/`, which keeps the image small.
- **Env vars:** read in `main.py` lines 71–72 with `os.environ.get("MODEL_PATH", default)` and `os.environ.get("DEVICE","cpu")`. `PORT` is used only by the Dockerfile CMD. On Render they can be changed in the service's **Environment** tab.
- **Model service:** the model is **in-process**. It is loaded once at import time (main.py lines 85–95) and reused by every request. **No external AI APIs and no API keys/secrets.**
- **Why the app imports only `gan/models.py`** (main.py line 48): it avoids torchvision and the dataset code in deployment, so the image is smaller. `load_generator` is duplicated in main.py lines 57–67 for that reason.
- **Alternative:** Render.com (DEPLOYMENT.md §2). The CMD's `${PORT}` lets Render inject its own port.
- **Health check:** `GET /api/health`.

**Demo:** open `https://gan-synthetic-fashion.onrender.com` (your service URL), show the badge "Model loaded (improved, cpu)", then Generate. Show the Render **Logs** tab with the `[app] loaded generator ...` line, `/docs` on the live URL, and the **Files** tab (Dockerfile, models/generator.pt).

**Q: "Do you need Git LFS?"**
A: "generator.pt is about 1.5 MB, below HF's 10 MB plain-git limit, so no."

**Q: "What happens if the Space is asleep?"**
A: "Render's free tier spins the service down after 15 min idle. The first visit cold-starts it in about a minute. We warmed it up before the viva."

**Q: "Is there a database?"**
A: "No. Generation is stateless and deterministic from the seed. Weights are a file. Metrics are static JSON. There are no users or history to persist, so a DB would add complexity for nothing."

### D. Code Comprehension (3 marks, individual)

#### D.1 File-by-file
| File | Purpose | Key items |
|---|---|---|
| `gan/models.py` | All networks | `Z_DIM=100` (18), `_sn` (23–25), `Generator` (28–73), `Discriminator` (76–126), `SmallCNN` (129–169), `weights_init` (172–182) |
| `gan/data.py` | Data loading/preprocessing | `CLASS_NAMES` (19–22), `TRANSFORM` Pad(2)/ToTensor/Normalize (26–30), `get_loader` (37–39), `load_as_tensors` (42–48, pads manually, `*2-1`), `balanced_subset_indices` (51–59) |
| `gan/train_gan.py` | GAN training | `VARIANTS` (36–41), `d_loss_fn` (45–51), `g_loss_fn` (54–58), `update_ema` (61–67), `train` (71–150), `load_generator` (153–160), CLI (163–172) |
| `gan/evaluate.py` | Quality/diversity metrics | `train_classifier` (52–92), `accuracy` (96–101), `get_evaluator` (104–122), `feats_and_probs` (127–134), `fid_from_feats` (137–145), `classifier_score` (148–151), `precision_recall` (159–168), `intra_class_diversity` (171–178), `nn_pixel_distance` (182–189), `generate` (193–201), `evaluate_generator` (205–227), `main` (230–267) |
| `gan/downstream.py` | Usefulness experiments | `STEPS=2000` (35), `WIDTH=16` (36), `LOW_DATA` (37), `GENERATORS` (38), `_fit_eval` (41–43), `run` (46–106), CLI `--seeds` (112) |
| `gan/make_figures.py` | Figures + tables | `fig_samples` (49), `fig_losses` (68), `fig_progress` (89), `fig_interpolation` (108), `fig_nearest_neighbours` (126), `fig_truncation` (145), `fig_metrics` (159), `fig_downstream` (197), `tables` (229) |
| `app/main.py` | FastAPI backend | config (71–79), model load (85–95), CORS (108–113), error handlers (120–145), schemas (152–170), helpers (174–251), endpoints (255–403), static mount (409) |
| `app/static/index.html` | UI layout | 4 cards: generate (43–77), interpolate (80–98), download (101–115), metrics (118–128) |
| `app/static/app.js` | UI logic | `postJSON` (23), `getJSON` (32), `handleResponse` (36), `readOptionalInt` (48), `checkInt` (56), `withLoading` (63), `init` (81), generate handler (125–155), generate-all (158–175), interpolate (178–199), download (202–231), `loadMetrics` (237–283) |
| `Dockerfile`, `requirements-deploy.txt`, `README_SPACE.md`, `.dockerignore` | Deployment | see §C |
| `run_app.bat` / `run_pipeline.bat` | Launch app / reproduce research | uvicorn on 127.0.0.1:8000 / the six pipeline steps |

#### D.2 Key code walkthroughs

**Generator.forward (models.py 70–73)**
```python
h = z * self.label_emb(labels)              # (B,100) * (B,100) elementwise
h = self.fc(h).view(-1, self.ngf * 4, 4, 4) # Linear 100→2048, BN1d, ReLU → (B,128,4,4)
return self.net(h)                          # ConvT→8x8(64) → 16x16(32) → 32x32(1) → Tanh
```
- `label_emb = nn.Embedding(10, 100)` (line 48): a **learned** 100-d vector per class. Multiplying it into z (a multiplicative interaction) tells G *which* class to draw, while z controls *style*.
- `ConvTranspose2d(k=4, s=2, p=1)` exactly doubles the spatial size: out = (in−1)·2 − 2 + 4 = 2·in.
- `Tanh` (line 67) bounds the output to [-1, 1], matching the data normalisation.

**Discriminator (models.py 91–126), projection branch**
- `block()` (100–106): Conv(4, 2, 1) halves the size, optionally wrapped in SN (`_sn`). BatchNorm is added **only if `bn and not use_sn`** (line 103), so the baseline gets BN and the improved model gets SN. LeakyReLU 0.2.
- Features: 32→16→8→4, channels 32→64→128, flattened to `feat_dim = 128·4·4 = 2048` (line 113).
- `forward` (118–126):
```python
if self.cond == "concat":                                   # baseline
    lab = self.label_map(labels).view(-1, 1, 32, 32)        # learned 1024-d map per class
    x = torch.cat([x, lab], dim=1)                          # 2-channel input
h = self.features(x).flatten(1)                             # φ(x), (B,2048)
score = self.out(h).squeeze(1)                              # ψ(φ(x)): unconditional realism
if self.cond == "projection":
    score = score + (self.embed(labels) * h).sum(dim=1)     # + <embed(y), φ(x)>
```
The output is a raw logit with no sigmoid: BCE-with-logits applies the sigmoid internally, and hinge needs unbounded scores.

**Training loop (train_gan.py 96–132)**
- **D-step (104–112):** `fake = G(z, labels)` uses the **real batch's labels**. Then `real_scores = D(real, labels)`, `fake_scores = D(fake.detach(), labels)`, `d_loss`, `opt_d.zero_grad → backward → step`.
- **Why `.detach()` (line 108):** it cuts the graph at `fake`, so `d_loss.backward()` stops at D and does not backpropagate into G. We want to update only D here. It also saves a full backward pass through G. (Subtlety: because `opt_g.zero_grad` at line 118 clears G's gradients before the G-step, removing `.detach()` would mostly waste compute, not corrupt training. See Drill 15.)
- **G-step (114–120):** fresh `z` and **random labels** `torch.randint(0, 10, (bs,))`, then `g_loss = g_loss_fn(kind, D(G(z, gen_labels), gen_labels))` and `opt_g` step. There is no detach here: gradients flow through D into G, but only `opt_g.step()` is called, so D's weights do not change (D's grads get cleared by `opt_d.zero_grad` on the next iteration).
- **EMA (121–122):** after every G-step.
- Logging (124–132): mean d_loss, g_loss, D(x), D(G(z)) per epoch. A fixed-noise 10×10 grid is saved every epoch from the EMA generator if it exists (134–139).

**Losses (train_gan.py 45–58)**
- BCE D (48–49): `BCEwithlogits(real, 1) + BCEwithlogits(fake, 0)`. Chance level = 2·ln2 ≈ 1.386.
- Hinge D (51): `relu(1 − real).mean() + relu(1 + fake).mean()`. D only cares until real ≥ +1 and fake ≤ −1 (a margin), which avoids overconfident gradients. Chance level (both scores 0) = **2.0**.
- G BCE (57): **non-saturating** `BCE(fake, 1)` = −log D(G(z)). This gives strong gradients early, when D easily rejects fakes.
- G hinge (58): `-fake_scores.mean()`, which pushes D's score on fakes upward.
- Any `kind` other than `"bce"` falls through to hinge.

**Spectral norm (models.py 15, 23–25, 101, 114, 116):** `torch.nn.utils.spectral_norm(layer)` reparameterises W → W/σ(W). σ is the largest singular value, estimated with one power-iteration step per forward pass (stored in buffers `weight_u`). Every D layer then has Lipschitz constant ≤ 1, so D is smooth, its gradients are bounded, and training is stable. `weights_init` handles SN layers via `weight_orig` (line 176).

**update_ema (train_gan.py 61–67)**
```python
p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)   # θ_ema = 0.999·θ_ema + 0.001·θ
b_ema.copy_(b)                                        # BN running stats copied directly
```
`@torch.no_grad()` because this is not part of the graph. The effective window is about 1/(1−0.999) = 1000 steps, roughly 2 epochs. It averages out the oscillation of the adversarial game and gave FID 9.73 → 7.90.

**TTUR (train_gan.py 39–40, 87–88):** `lr_d=4e-4`, `lr_g=2e-4`, `betas=(0.0, 0.9)`. D learns faster, so it stays near-optimal for each G with one D step per G step (no n_critic loop). β1 = 0 removes momentum, which can cause oscillation in a two-player game.

**fid_from_feats (evaluate.py 137–145)**
```python
mu1, mu2 = f1.mean(0), f2.mean(0); s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)        # matrix square root
if not np.isfinite(covmean).all(): ... add 1e-6·I and retry  # numerical safety
covmean = covmean.real                                    # drop tiny imaginary parts
return ||mu1-mu2||² + Tr(s1 + s2 − 2·covmean)
```
Features are 256-d, from `SmallCNN.features()` (models.py 164–166, penultimate layer). Real side: 10k test images. Generated side: 10k images (1000 per class).

**precision_recall (evaluate.py 159–168):** k = 3.
- `radii(f)` returns each point's distance to its 3rd nearest neighbour. `kthvalue(k+1)` skips the zero self-distance.
- Precision = fraction of fakes that fall inside **some** real point's ball: `(d_fr <= r_real[None,:]).any(1)`.
- Recall = fraction of reals inside some fake's ball: `(d_fr.T <= r_fake[None,:]).any(1)`.
- Computed on 5000 vs 5000 samples (line 211–212).

**classifier_score (evaluate.py 148–151):** `py = mean p(y|x)`, `KL = Σ p log(p/py)`, return `exp(mean KL)`. The maximum is 10 (confident and evenly spread over 10 classes).

**train_classifier, 50/50 mixing (evaluate.py 52–92)**
- If both real and synthetic data are given (lines 72–75): `sample(x, y, batch_size // 2)` real (64) + `sample(x_syn, y_syn, batch_size - batch_size // 2)` synthetic (64), concatenated. This keeps 100 real images from being drowned by 60k synthetic ones.
- Real only (76–77) or synthetic only (78–79) otherwise.
- Random horizontal flip augmentation (82–83). Adam 1e-3 + cosine LR (63–64). A fixed number of steps, sampled with replacement through a seeded `torch.Generator` (61, 66–68).
- `model.eval()` at the end, so dropout and BN switch to inference mode.

**App generate endpoint (main.py 274–295)**
```python
require_model()                                   # 503 if G is None
class_id = resolve_class(req.class_id, req.class_name)
seed = pick_seed(req.seed)                        # random if None, returned to the user
z = sample_noise(req.num_images, seed, req.truncation)
labels = torch.full((req.num_images,), class_id, dtype=torch.long)
imgs = run_generator(z, labels)                   # uint8 [N,32,32]
return {..., "images": [to_data_uri(to_png_bytes(a, DISPLAY_SIZE)) for a in imgs],
        "grid": to_data_uri(make_grid(imgs, ncols=min(8, len(imgs)))), "time_ms": ...}
```
- **Truncation** (`sample_noise`, 197–214): `torch.Generator().manual_seed(seed)` (CPU RNG, so the result is reproducible on any machine), `z = randn·truncation`, and if truncation < 1 also `clamp(±2·truncation)`. Below 1 the images are cleaner and more typical but less diverse. Above 1 there is more variety and more artefacts.
- **run_generator** (217–222): `@torch.no_grad()`, `G(z, labels)` → `(clamp(-1, 1) + 1)/2·255` → `.round().byte()` → numpy `[N, 32, 32]`.
- **to_png_bytes** (225–232): `Image.fromarray` (mode "L", grayscale) → `resize(128, LANCZOS)` (smooth interpolation instead of blocky pixels) → PNG into a `BytesIO`.
- **to_data_uri** (235–237): `"data:image/png;base64," + base64.b64encode(png)`. The browser displays this directly in `<img src>`, so no file storage and no second request are needed.

**app.js fetch call (app.js 125–155)**
`e.preventDefault()` stops the form from reloading the page. The handler builds `body` (127–132), validates it (135–138), then `withLoading(...)` shows the spinner and disables the button. `await postJSON("/api/generate", body)` sends the request. For each `data.images` it creates an `<img>`, sets the info text, and writes `seed_used` back into the seed box.

#### D.3 Model loading in the app (main.py 57–67, 85–95)
`torch.load(path, map_location=device)` returns `{"state_dict", "meta"}`. The app rebuilds `Generator(meta["z_dim"], meta["num_classes"], meta["ngf"])`, calls `load_state_dict`, then **`G.eval()`** (line 66). This runs once at import. A failure sets `LOAD_ERROR`, the server still starts, and `/api/health` shows `model_loaded: false`.

#### D.4 Trace one request: click "Generate" → pixels on screen
1. User clicks `<button type="submit" id="gen-btn">Generate</button>` (index.html 67). The form `#gen-form` fires `submit`.
2. `app.js` 125: the listener calls `e.preventDefault()`.
3. app.js 127–132 builds `body = {class_id: Number(select), num_images: Number(slider), seed: readOptionalInt(seedBox), truncation: Number(slider)}`.
4. app.js 135–138: `checkInt(...)`. On failure, `showError(#gen-error)` and stop.
5. app.js 140: `withLoading()` hides the old error, shows the spinner, disables the button.
6. app.js 141 → `postJSON` (23) → `fetch("/api/generate", POST, JSON)`.
7. **uvicorn** receives the HTTP request and passes it to the FastAPI ASGI app. CORSMiddleware passes it through (same origin).
8. FastAPI routing matches `@app.post("/api/generate")` (main.py 274). API routes are registered before the `/` static mount (line 409).
9. **Pydantic** parses the JSON into `GenerateRequest` (152–157) and checks `ge/le`. If invalid, `validation_error_handler` (120–132) returns 422 `{"error": ...}`.
10. `generate(req)` (275): `require_model()` (174) → `resolve_class()` (180) → `pick_seed()` (192).
11. `sample_noise()` (197–214) returns `z [N, 100]`.
12. `torch.full(..., class_id)` (283) returns `labels [N]`.
13. `run_generator()` (217–222) → **`Generator.forward`** (models.py 70–73): embedding × z → fc → BN → ReLU → 3× ConvT → Tanh → `[N, 1, 32, 32]` in [-1, 1] → scaled to uint8 `[N, 32, 32]`.
14. For each image: `to_png_bytes(a, 128)` (225) → `to_data_uri` (235). `make_grid` (240) builds the grid.
15. FastAPI serialises the dict to JSON → HTTP 200 → back to the browser.
16. `handleResponse` (app.js 36): `res.json()`, `res.ok` is true, return `data`.
17. app.js 143–149: clear the outputs, then for each `src` create an `<img>` with `img.src = src` and append it to `#gen-output`.
18. The browser decodes the base64 PNG and paints it. CSS (`style.css`) sizes the grid.
19. app.js 150–153: info line and seed box. `finally` (72–74) hides the spinner and re-enables the button.

#### D.5 Libraries and their roles
| Library | Role here |
|---|---|
| **torch** | Tensors, autograd, `nn` layers (Embedding, ConvTranspose2d, BatchNorm, spectral_norm), Adam, `torch.no_grad`, `torch.cdist` for distances, saving/loading checkpoints |
| **torchvision** | `datasets.FashionMNIST` download, `transforms` (Pad, ToTensor, Normalize), `save_image` / `make_grid` for sample grids. **Not** used by the web app |
| **numpy** | Feature arrays for metrics, `np.cov`, random subset selection, `pick_seed` random seed, uint8 image arrays |
| **scipy.linalg.sqrtm** | Matrix square root (Σ₁Σ₂)^½ in FID |
| **matplotlib** | All report figures (`Agg` backend = no display needed) |
| **FastAPI** | Web framework: routing, request parsing, automatic `/docs` (OpenAPI/Swagger), exception handlers, static files, CORS middleware |
| **Pydantic** | Request schemas with `Field(ge, le)` validation, which produce 422 on bad input |
| **Uvicorn** | ASGI server that actually listens on the port and runs the FastAPI app |
| **Pillow (PIL)** | uint8 array → grayscale image, LANCZOS upscaling, PNG encoding, grid canvas |
| stdlib `base64, io, zipfile, csv` | Data URIs, in-memory buffers, zip dataset export with labels.csv |

**Likely D questions**
- **"What does `@torch.no_grad()` do vs `G.eval()`?"** "no_grad turns off gradient tracking, which saves memory and time. eval() changes layer *behaviour*: BatchNorm uses its stored running statistics and dropout turns off. They are independent, and we need both."
- **"Why `map_location`?"** "So a checkpoint saved on any device loads onto the CPU."
- **"Why `drop_last=train`?"** (data.py 39) "It avoids a tiny last batch, which would give noisy BatchNorm statistics."
- **"Where are class names defined?"** "`gan/data.py` 19–22, and duplicated in `app/main.py` 51–54, because the app does not import data.py (it would pull in torchvision). The order must match the label indices used during training."

### E. Architecture & Workflow (1 mark, individual)
- **Components:** (1) offline research pipeline (`gan/`), (2) model artifact `models/generator.pt`, (3) backend FastAPI + PyTorch inference (`app/main.py`), (4) frontend static HTML/CSS/JS (`app/static/`), (5) static results JSON, (6) deployment container.
- **No database.** The app is stateless. Images are a deterministic function of (seed, class, truncation). The model is a file and the metrics are JSON. No users, sessions or history.
- **Interaction:** browser ↔ (HTTP JSON, same origin) ↔ FastAPI ↔ (Python function call) ↔ PyTorch Generator in RAM. `/api/metrics` reads `results/*.json` from disk on each request.
- **Complete workflow:** data → train two GANs → evaluate (quality/diversity/memorisation) → downstream (usefulness) → figures → copy the best generator (improved EMA) → Docker → HF Space → user generates and downloads datasets.
- **Q: "Why serve the frontend from the backend?"** "One origin means no CORS problems, one deployment, and one URL. CORS `*` is still enabled so a separately hosted frontend could call it."

### F. AI/ML Concepts (1 mark, individual)
- **Technique:** conditional GAN (cGAN). DCGAN generator, projection discriminator with spectral norm, hinge loss, TTUR, EMA.
- **Why a GAN:** the task explicitly asks for GAN-based generation. GANs give sharp samples and **one forward pass per image** (milliseconds on CPU, ideal for free hosting). Diffusion would need hundreds of steps and much more compute. A VAE would give blurry images.
- **Why PyTorch:** dynamic graphs, easy debugging, `spectral_norm` built in, standard in GAN research. **Why FastAPI:** it is Python (same language as the model), validates with Pydantic, and generates `/docs` automatically.
- **Embeddings:**
  - G `label_emb` (10×100): a class vector multiplied into z.
  - D projection `embed` (10×2048): its inner product with image features φ(x) measures "does this image match class y?".
  - Baseline `label_map` (10×1024): reshaped to a 32×32 channel.
  - Evaluator 256-d features: the embedding space used for FID/precision/recall.
- **Latent space z:** 100-d N(0, I). Interpolation (main.py 298–319) shows that it is continuous.
- **Prompts / RAG / agents / fine-tuning:** **not applicable.** This is not an LLM system. The closest thing to a "prompt" is the class label plus seed. There is no retrieval, no agents and no fine-tuning: everything was trained from scratch, including the evaluator. Possible future work: fine-tuning a pretrained GAN, or text-conditioned generation.
- **Limitation (name at least one):** information leakage in the low-data experiment, FID ≠ usefulness, custom-feature FID not comparable, 32×32 grayscale only, CPU budget (20 epochs, small nets), weak classes (Shirt 0.715, Coat 0.775 class accuracy), single training seed per GAN.

### G. Live modification & debugging (2 marks, individual, no AI)
See §4 for the drills. General method: **locate → change → restart → verify via the UI or `/docs` → explain the effect.**

---

## 3. AI/ML concept cheat-sheet

**GAN minimax (conditional):** min_G max_D V = E_{x,y}[log D(x|y)] + E_{z,y}[log(1 − D(G(z|y)|y))]
- The optimal D for a fixed G is D* = p_data/(p_data + p_g). Plugging it in gives V = −log 4 + 2·JSD(p_data‖p_g), so G minimises the Jensen–Shannon divergence.
- **Non-saturating G loss:** maximise log D(G(z)) instead of minimising log(1 − D(G(z))). The second form has vanishing gradients early, when D(G(z)) ≈ 0.

**Nash equilibrium:** neither player can improve alone. Ideally p_g = p_data and D = ½ everywhere (logit 0). In practice training oscillates around it.

**Hinge D loss ≈ 1.92 at the end (improved model)**, with D(x) ≈ +0.027 and D(G(z)) ≈ −0.048. Since L_D = relu(1 − D(x)) + relu(1 + D(G(z))), both scores near 0 give ≈ 2. Two readings:
1. *Optimistic:* this is the equilibrium signature. D cannot separate real from fake, so the samples match the data well, consistent with the good FID and precision.
2. *Cautious:* a heavily constrained D (spectral norm, small ndf = 32) may simply be **too weak** to separate them, giving little learning signal (G loss ≈ 0.057). D near chance does **not prove** the samples are perfect. GAN losses are not quality metrics, which is exactly why we measure FID, P/R and TSTR.

The baseline ends at D loss 1.02 (chance = 1.386), with D(x) = +0.65 and D(G(z)) = −0.65: its D still separates somewhat.

**Mode collapse:** G produces only a few modes (e.g. one kind of shoe). Signs are low recall, a diversity ratio far below 1, and repetitive grids. Our baseline has mild **mode dropping** (recall 0.645, diversity 0.931, T-shirt diversity 0.85). The improved model reduces it (0.691 / 0.959). Remedies: SN, hinge, EMA, conditioning, minibatch discrimination.

**Why conditional:** we need **labelled** synthetic data for classifier training. Conditioning also splits a hard multimodal problem into 10 easier ones, and helps against mode collapse.

**DCGAN rules (Radford 2015):** strided convs and transposed convs instead of pooling; BatchNorm in G (and in D for the baseline); ReLU in G and Tanh at the output; LeakyReLU(0.2) in D; no hidden fully connected layers except the initial projection; Adam with lr 2e-4 and β1 = 0.5; N(0, 0.02) init (`weights_init`).

**Spectral norm / Lipschitz:** a function is K-Lipschitz if |f(a) − f(b)| ≤ K·|a − b|. Dividing each W by its largest singular value σ(W) makes each linear layer 1-Lipschitz, and LeakyReLU is 1-Lipschitz, so the whole of D is too. This prevents exploding D gradients and stabilises training. It is cheap: one power iteration per step.

**Hinge loss:** L_D = E[max(0, 1 − D(x))] + E[max(0, 1 + D(G(z)))] and L_G = −E[D(G(z))]. It is margin-based: D stops pushing samples that are already correct beyond the margin. Used in SN-GAN and BigGAN.

**Projection discriminator (Miyato & Koyama 2018):** D(x, y) = ψ(φ(x)) + embed(y)ᵀφ(x). This comes from the log-likelihood-ratio form of an optimal conditional D. It works better than concatenating the label at the input, because the label interacts with high-level features.

**TTUR (Heusel 2017):** separate learning rates (D 4e-4 > G 2e-4) converge to a local Nash equilibrium. It replaces multiple D steps per G step.

**EMA:** θ_ema ← βθ_ema + (1 − β)θ with β = 0.999. The averaged weights sit at a smoother point than the oscillating iterate. Used only for sampling. Effect: FID 9.73 → 7.90.

**Truncation trick (BigGAN):** sample z from a narrower distribution (scale 0.1–1, clip ±2·t). This trades diversity for fidelity. The UI's truncation slider does this, and `results/figures/truncation.png` shows it.

**FID:** ‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2(Σ_rΣ_g)^½). It is the Fréchet (Wasserstein-2) distance between Gaussians fitted to the features. It captures quality *and* diversity together; lower is better. Real-vs-real here is 1.13.

**IS / classifier score:** exp(E_x KL(p(y|x) ‖ p(y))). High when each image is classified confidently *and* the classes are balanced. Max = 10, real = 8.40. It ignores within-class diversity and doesn't compare against real data.

**Precision/recall (Kynkäänniemi 2019):** k-NN balls around the real features approximate the real manifold. Precision = fraction of fakes inside it (fidelity). Recall = fraction of reals inside the fake manifold (coverage). They separate the two failure modes that FID mixes together.

**Why custom evaluator features:** Inception-v3 was trained on 299×299 RGB ImageNet photos. Upscaling 32×32 grayscale clothing produces off-distribution features. A CNN trained on Fashion-MNIST (92.53% accuracy) has features that encode clothing semantics. The trade-off is that the numbers are not comparable with papers.

**TRTR / TSTR (Esteban 2017):** Train-Real-Test-Real is the reference. Train-Synthetic-Test-Real measures how much class-discriminative information the synthetic set contains. Our TSTR/TRTR ratio is 86.1/90.5 ≈ 95%.

**Leakage caveat:** the GAN saw all 60k labelled training images. In the low-data setting the classifier sees 10 real images per class plus 60k images from a model that "knows" the other 59,900 real ones. That is not a real low-data scenario. A fair protocol trains the GAN on the same N/class subset, and its gains would be much smaller. Treat +12.5 points as an **upper bound**.

**FID-vs-utility paradox:** improved_ema has the better FID (7.9 vs 13.8) but worse TSTR (86.09 vs 86.81, a gap of about 5 standard deviations over 3 seeds). FID measures global distribution match in the evaluator feature space. Usefulness depends on class separability and on hard, boundary examples. EMA makes samples smoother and more "typical", so fewer of them sit near class boundaries. The baseline's class accuracy is also marginally higher (0.915 vs 0.913) and it has stronger per-class performance on Coat. **Conclusion: evaluate usefulness directly; don't trust FID alone.**

**Real + synthetic at full data, −1.0:** with 50/50 mixing, half of every batch is synthetic, which is slightly off-distribution. That dilutes 60k good real images. Synthetic data only helps when real data is scarce.

**GAN vs VAE vs Diffusion**
| | GAN | VAE | Diffusion |
|---|---|---|---|
| Sample quality | sharp | blurry | best |
| Diversity / coverage | risk of mode collapse | good | best |
| Sampling speed | **1 forward pass** | 1 pass | 50–1000 steps |
| Training | unstable adversarial game | stable, ELBO | stable, but heavy compute |
| Likelihood | none | lower bound | lower bound |
| Latent space | yes (z, interpolation) | yes (encoder) | noise trajectory |

**Why GAN:** it's the assignment brief; it is fast to sample on a CPU host; it is trainable on a CPU in about 1 h; it gives sharp images; and it has an explicit latent space for interpolation and truncation demos.

**Limitations:** (1) leakage in low-data gains; (2) FID uses custom features, so it isn't comparable to the literature; (3) FID ≠ usefulness; (4) only 20 epochs, small nets, CPU-bound; (5) one training seed per GAN, so there is no variance across GAN runs; (6) 32×32 grayscale, an easy domain; (7) weak classes Shirt and Coat (confused with T-shirt/Pullover); (8) recall 0.69 vs real 0.87, so not full coverage; (9) the memorisation check is pixel L2 only, though the NN distance for generated images (7.47–7.92) ≥ real test→train (7.15) shows no copying.

---

## 4. Live modification and debugging drills
**Workflow for each drill:** open the file, find the line, change it, save, **restart the server** (Ctrl+C in the run_app window, then run `run_app.bat` again; it has no `--reload`), and verify.
- For backend iteration, use `.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000` so the server restarts on save.
- For **frontend-only** changes no restart is needed: hard-refresh the browser with **Ctrl+F5**.
- **Quick backend check without a browser** (run from the project root):
  `.venv\Scripts\python -c "from fastapi.testclient import TestClient; import app.main as m; c=TestClient(m.app); print(c.post('/api/generate', json={'class_id':7,'num_images':2,'seed':1}).status_code)"`
- ⚠ Running `python -m gan.train_gan --variant X` **overwrites `runs/X/`**. For quick experiments use `out_dir`:
  `.venv\Scripts\python -c "from gan.train_gan import train; train('improved', epochs=1, out_dir='runs/demo', ngf=32, ndf=32)"` (about 3 min on CPU). `models/generator.pt`, which the app uses, is never touched by training.

### Drill 1: "Allow up to 100 images per request"
- `app/main.py` 77: `MAX_IMAGES = 64` → `MAX_IMAGES = 100`. Pydantic uses it at line 155 (`le=MAX_IMAGES`).
- The frontend also limits it: `index.html` 51 `max="64"` → `max="100"`, and `app.js` 136 `checkInt("Number of images", body.num_images, 1, 64)` → `1, 100`.
- **Effect:** backend and UI both allow 100. If you change only the backend, the slider still stops at 64. If you change only the frontend, the server answers 422 "less than or equal to 64". **This shows why the two layers must agree.**
- **Verify:** `/docs` → POST /api/generate `{"class_id":1,"num_images":100}` → 200.

### Drill 2: "Change the default truncation to 0.7"
- `main.py` 157: `truncation: float = Field(1.0, ...)` → `Field(0.7, ...)`. Also `GenerateAllRequest` line 170.
- **Important:** the UI always *sends* truncation, so the backend default only applies to API calls that omit it (`/docs`, curl). For the UI default, change `index.html` 62 `value="1.0"` → `value="0.7"` and line 61 `<b id="trunc-value">1.00</b>` → `0.70`.
- **Effect:** cleaner but less varied images by default (z is scaled by 0.7 and clipped to ±1.4).
- **Verify:** `/docs` with `{"class_id":0}`: the response shows `"truncation": 0.7`.

### Drill 3: "Reject negative seeds"
- **Already implemented.** `main.py` 156: `seed: Optional[int] = Field(None, ge=0, le=2**31 - 1, ...)`, and the same in lines 162–163 and 168. Show it, then demonstrate: `/docs` with `{"class_id":1,"seed":-5}` → 422 `"seed: Input should be greater than or equal to 0"` (verified).
- If the examiner asks you to *remove and re-add* it: without `ge=0` a negative seed is **silently accepted** (`torch.Generator().manual_seed(-5)` works), so validation is our only guard.
- **Variant, a custom rule ("seed must be < 1,000,000"):** change `le=2**31 - 1` → `le=999_999` on line 156. Or add a Pydantic v2 validator inside `GenerateRequest`:
```python
from pydantic import BaseModel, Field, field_validator   # line 39
    @field_validator("class_name")
    @classmethod
    def not_blank(cls, v):
        if v is not None and not v.strip():
            raise ValueError("class_name must not be empty")
        return v
```
  Result: 422 `"class_name: Value error, class_name must not be empty"`.

### Drill 4: "Add an endpoint GET /api/random that returns one random image of a random class"
Insert in `main.py` **before line 406** (the frontend mount). Routes registered *after* `app.mount("/", ...)` are shadowed by the static mount and return 404.
```python
@app.get("/api/random")
def random_image(seed: Optional[int] = Query(None, ge=0, le=2**31 - 1)):
    """One random image of a random class."""
    require_model()
    seed = pick_seed(seed)
    class_id = int(np.random.default_rng(seed).integers(0, NUM_CLASSES))
    z = sample_noise(1, seed)
    imgs = run_generator(z, torch.tensor([class_id]))
    return {"class_id": class_id, "class_name": CLASS_NAMES[class_id], "seed_used": seed,
            "image": to_data_uri(to_png_bytes(imgs[0], DISPLAY_SIZE))}
```
- Works with batch size 1 only because G is in `eval()` mode (see Drill 18).
- **Verify:** restart → `/docs` shows GET /api/random → Try it out. Or open `http://localhost:8000/api/random` in the browser and paste the `image` string into the address bar to see the image.
- Optional frontend button: `<button type="button" id="rand-btn" class="secondary">Surprise me</button>` in index.html after line 68, plus this in app.js:
  `$("rand-btn").addEventListener("click", async () => { const d = await getJSON("/api/random"); $("gen-output").innerHTML = `<img src="${d.image}" alt="${d.class_name}">`; $("gen-info").textContent = d.class_name; });`

### Drill 5: "Make the displayed images bigger/smaller"
- `main.py` 76: `DISPLAY_SIZE = 128` → `256`. It is used at lines 292 and 316.
- **Effect:** each PNG is upscaled to 256×256 with LANCZOS, giving a larger, smoother image and a bigger base64 payload. The model still produces 32×32, so no detail is added. The zip download (line 392) stays at native 32×32. The grid cell size is separate (`make_grid` default `cell=64`, line 240).
- **Verify:** generate, then right-click an image → open in new tab → check the size. CSS may also constrain the display size.

### Drill 6: "Train for more epochs / change the learning rate"
- Epochs: `run_pipeline.bat` 74–75 `--epochs 20`. The CLI default is `train_gan.py` 166 `default=30`. Function signature: line 71 `epochs=30`.
- LR: `train_gan.py` `VARIANTS` lines 37–40, e.g. improved `lr_d=4e-4` → `2e-4` (removes TTUR).
- **Effect:** more epochs means about 3 min each on CPU, and usually lower FID up to a point. Equal LRs lose the TTUR benefit and D may lag behind.
- **Verify:** quick 1-epoch run with `out_dir='runs/demo'` (see the header). The printed `cfg` shows the new lr. Inspect `runs/demo/samples/epoch_001.png`.

### Drill 7: "Change the latent dimension Z_DIM to 128": the checkpoint trap
- `models.py` 18: `Z_DIM = 100` → `128`.
- **What breaks and what doesn't:**
  - The **existing checkpoint still loads in the app**. `load_generator` (main.py 64 and train_gan.py 157) rebuilds G from `meta["z_dim"]` (= 100) stored in the checkpoint, and the app's `Z_DIM` comes from `META` (main.py 90).
  - **New training** uses 128 (train_gan.py 81, 91, 105, 115).
  - A **new 128-d checkpoint** then works in the app automatically, because the app reads meta.
  - `make_figures.py` **hardcodes 100** (lines 54, 113, 134, 150), so it would crash with a shape mismatch (`mat1 and mat2 shapes cannot be multiplied`) for a 128-d model.
  - What *does* break loading is hardcoding the architecture. For example, `Generator(128, 10, 32)` with the old weights → `RuntimeError: size mismatch for label_emb.weight: copying a param with shape [10, 100] ... current model is [10, 128]`, and the same for `fc.0.weight`. Changing `ngf` or adding a layer has the same effect.
- **One-line proof:** `.venv\Scripts\python -c "import torch; from gan.models import Generator; G=Generator(128,10,32); G.load_state_dict(torch.load('models/generator.pt')['state_dict'])"` → size-mismatch error.
- **Effect of a bigger z:** more capacity for variation. It needs retraining, and the parameter count of `label_emb` and `fc` grows.

### Drill 8: "Switch the baseline to hinge loss"
- `train_gan.py` 37: `loss="bce"` → `loss="hinge"`. `d_loss_fn`/`g_loss_fn` take the hinge branch (lines 51, 58).
- **Effect:** the D-loss scale changes (chance level 2 instead of 1.386). The ablation then isolates SN + projection + TTUR + EMA.
- **Verify:** 1-epoch run to `runs/demo`. The log line `cfg={... 'loss': 'hinge' ...}`.

### Drill 9: "Change the EMA decay to 0.99"
- `train_gan.py` 122: `update_ema(G_ema, G)` → `update_ema(G_ema, G, decay=0.99)`. Or change the default at line 62.
- **Effect:** the window shrinks from ~1000 to ~100 steps, so the EMA follows G more closely: less smoothing, a smaller FID gain. With 0.9999 (~10k steps, about 21 epochs) the EMA lags behind and includes early, bad weights.
- **Verify:** `.venv\Scripts\python -c "import torch,copy; from gan.train_gan import update_ema; a=torch.nn.Linear(1,1); b=copy.deepcopy(a); torch.nn.init.ones_(a.weight); torch.nn.init.zeros_(b.weight); update_ema(b,a,decay=0.99); print(b.weight)"` → 0.01.

### Drill 10: "Change k in precision/recall to 5"
- `evaluate.py` 159: `def precision_recall(real_f, fake_f, k=3)` → `k=5`.
- **Effect:** each k-NN ball is bigger, so the manifolds are "fatter" and **both precision and recall rise**. That holds for the real reference too. Only compare models at the same k.
- **Verify:** re-run `.venv\Scripts\python -m gan.evaluate` (a few minutes; it overwrites metrics.json, so back it up first). Or a toy check:
  `.venv\Scripts\python -c "import numpy as np; from gan.evaluate import precision_recall as pr; r=np.random.randn(500,8); f=np.random.randn(500,8)*1.3; print(pr(r,f,3), pr(r,f,5))"`

### Drill 11: "Use 5 seeds / fewer training steps in downstream"
- Seeds: `downstream.py` 112 `default=3`, or the CLI `--seeds 5` (run_pipeline.bat 77). Steps: line 35 `STEPS = 2000`.
- **Effect:** more seeds give a more reliable mean ± std and take longer. Fewer steps lower all accuracies and might change the low-data conclusions.
- **Verify:** `.venv\Scripts\python -m gan.downstream --part real --seeds 1` (real-only, quicker). ⚠ This rewrites `results/downstream_real.json`.

### Drill 12: "Change the 50/50 real/synthetic mix to 25% real"
- `evaluate.py` 73–74:
```python
n_real = batch_size // 4                                  # was batch_size // 2
xr, yr = sample(x, y, n_real)
xs, ys = sample(x_syn, y_syn, batch_size - n_real)
```
- **Effect:** more synthetic influence. It may help at 10 per class (with less overfitting to 100 images) but **hurt at full data**. The current full real+synth result is already −1.0 at 50%. A cleaner version adds a `real_frac=0.5` parameter to `train_classifier`.

### Drill 13: "Rename the Generate button / change the default slider value"
- `index.html` 67: `>Generate<` → `>Generate images<`.
- Slider default: `index.html` 51 `value="16"` → `value="8"`, **and** line 50 `<b id="num-value">16</b>` → `8`. That label is updated only on `input` events (app.js 119), so it would otherwise show 16 at load.
- Default class: `app.js` 109 `$("class-select").value = 7;` → `= 9` (Ankle boot).
- **Verify:** Ctrl+F5, no server restart.

### Drill 14: "Add client-side validation: truncation must be ≤ 1.5"
- `app.js` after line 136 (inside the `problem` expression):
```js
const problem =
    checkInt("Number of images", body.num_images, 1, 64) ||
    (body.truncation > 1.5 ? "Truncation must be at most 1.5." : "") ||
    (body.seed !== null ? checkInt("Seed", body.seed, 0, MAX_SEED) : "");
```
- Server-side too: `main.py` 157 `le=2.0` → `le=1.5`.

### Drill 15 (bug): missing `.detach()`
- **Bug:** `train_gan.py` 108 `D(fake.detach(), labels)` → `D(fake, labels)`.
- **Symptom:** training still runs, but each D-step **is slower** because it also backpropagates through G. Memory use rises.
- **Explain precisely:** `d_loss.backward()` writes gradients into G's parameters. They would push G to *help* D, which is the wrong direction. They are **discarded** because `opt_g.zero_grad(set_to_none=True)` (line 118) runs before `g_loss.backward()`, and `opt_d.step()` only updates D. So results barely change, but compute is wasted.
- If zero_grad were moved *after* the backward pass, or removed, G would receive the wrong-sign gradients and training would break.
- **Fix:** restore `.detach()`.

### Drill 16 (bug): Tanh removed
- **Bug:** `models.py` 67 `nn.Tanh(),` deleted.
- **Symptom (app):** the checkpoint **still loads**, because Tanh has no parameters and the state_dict keys are unchanged. But the output is no longer bounded. `run_generator` clamps to [-1, 1] (main.py 221), which hides out-of-range values, and the images look harsher and more saturated or contrasty than before.
- **Symptom (training):** G outputs an unbounded range while the real data is in [-1, 1]. D can exploit the range mismatch, and training becomes unstable.
- **Fix:** restore `nn.Tanh()`. It matches the `Normalize((0.5,), (0.5,))` data range.

### Drill 17 (bug): no Normalize
- **Bug:** `data.py` 29 `transforms.Normalize((0.5,), (0.5,)),` removed.
- **Symptom:** the real training images are in [0, 1] and the fakes in [-1, 1]. D can tell them apart by "any pixel < 0 means fake". G learns to output a [0, 1] range, so in the app (which maps [-1, 1] → [0, 255]) **the background turns mid-grey** (0 → 127) and the images look washed out.
- **Subtle point:** evaluation and downstream use `load_as_tensors` (data.py 42–48), which normalises **manually** (`*2.0 - 1.0`). That path is unaffected, so there is now a **train/eval preprocessing mismatch** and FID would get much worse.
- **Fix:** restore Normalize. Train-time and test-time preprocessing must be identical.

### Drill 18 (bug): labels hardcoded to 0
- **Bug (app):** `main.py` 283 `torch.full((req.num_images,), class_id, ...)` → `torch.full((req.num_images,), 0, ...)`.
- **Symptom:** whatever class you select, you get **T-shirts**, but the info line still says "Sneaker", because `class_name` comes from `CLASS_NAMES[class_id]` (line 289).
- **Bug (training variant):** `train_gan.py` 116 `gen_labels = torch.zeros(bs, ...)` → G only gets gradients for class 0. Other classes are never trained in the G-step, so the generate-all grid shows garbage rows for classes 1–9.
- **Fix:** use `class_id` / `torch.randint`.

### Drill 19 (bug): `G.eval()` missing in the app
- **Bug:** `main.py` 66 `G.eval()` deleted (the model stays in train mode).
- **Symptoms (verified):**
  1. `num_images = 1` → **HTTP 500** "Internal server error: ValueError". The log shows `Expected more than 1 value per channel when training, got input size torch.Size([1, 2048])`. BatchNorm1d in train mode can't compute batch statistics from one sample.
  2. For N > 1, BatchNorm normalises with the **current batch's** statistics instead of the learned running averages. So the same seed and image index give **different images depending on the batch size** (verified: the first 2 images differ between N = 2 and N = 4).
  3. The running stats are **updated on every request**, so the model slowly mutates.
- **Why `@torch.no_grad()` doesn't save you:** it disables gradients, not BatchNorm's train/eval behaviour.
- **Fix:** restore `G.eval()`.

### Drill 20 (bug): wrong class-name order
- **Bug:** in `main.py` 51–54, e.g. "Sandal" and "Sneaker" swapped.
- **Symptom:** selecting "5 - Sneaker" draws **sandals**. The images are correct for index 5, but the names are wrong. `class_name` lookup, zip filenames and labels.csv are all mislabelled, which would **poison a downstream dataset**.
- **Cause:** the GAN learned index → class from the training order in `gan/data.py` 19–22 (the Fashion-MNIST official order). The list is duplicated in the app.
- **Fix:** restore the order. A better design stores the class names inside the checkpoint `meta`.

### Drill 21 (bug): route after the static mount
- **Bug:** a new `@app.get("/api/x")` is placed **after** line 409.
- **Symptom:** 404 `{"detail":"Not Found"}`. The mount at "/" matches first.
- **Fix:** move the route above the mount (as the comment at line 407 says).

### Drill 22: "Change the evaluator so FID uses more samples"
- `evaluate.py` 193 `generate(G, n_per_class=1000, ...)`. `evaluate_generator` line 206 calls `generate(G)` with the default, so change it to `n_per_class=2000`.
- **Effect:** a less biased FID estimate (FID is biased upward for small n) and a slower run.

### General debugging checklist
1. **Read the traceback bottom-up.** The last line is the error type and message. Then find the first frame that is *our* file and line.
2. **Shapes:** add `print(x.shape, x.dtype, x.min().item(), x.max().item())` before the failing line. Typical failures: `mat1 and mat2 shapes cannot be multiplied` (Linear input size), `size mismatch` when loading (architecture ≠ checkpoint), `Expected more than 1 value per channel` (BatchNorm in train mode with batch 1).
3. **Server log:** the run_app.bat console shows `[app] unexpected error on /api/...: ValueError(...)` (main.py 144).
4. **`/docs`:** test each endpoint in isolation with Try it out. This separates backend bugs from frontend bugs.
5. **Browser DevTools (F12):** the **Console** tab shows JS errors (typos, undefined elements). The **Network** tab → click `generate` → check the Request payload, the Status (200 / 422 / 500) and the Response body.
6. **`/api/health`:** `model_loaded` and `error` tell you whether MODEL_PATH is wrong.
7. **Check the mode:** `G.training` should be False at inference.
8. Change **one thing** at a time, restart, and re-test.

---

## 5. Rapid-fire Q&A (25)
1. **Dataset and why?** Fashion-MNIST: 70k images, 10 classes, harder than MNIST, small enough to train a GAN on a CPU.
2. **Why pad to 32×32?** A power of two, so 4→8→16→32 up/down-sampling with stride-2 layers is clean.
3. **Why [-1, 1]?** It matches the generator's Tanh output range, and zero-centred inputs help optimisation.
4. **What is z?** 100-d Gaussian noise. It controls style and variation within a class.
5. **How is the label used in G?** Through a learned embedding, multiplied element-wise with z.
6. **How in D?** Baseline: a learned 32×32 label map concatenated as a channel. Improved: projection, the inner product of a class embedding with features.
7. **Why spectral norm?** It constrains D's Lipschitz constant, which stabilises training without the cost of a gradient penalty.
8. **Why not BatchNorm in the improved D?** SN already constrains the layers. BN makes D's output depend on the batch composition (real and fake batches are normalised separately).
9. **What is TTUR?** Different learning rates: D 4e-4, G 2e-4.
10. **What does EMA give?** Smoother weights. FID 9.73 → 7.90 for the same training run.
11. **Best FID?** 7.90 (improved + EMA). Real-vs-real 1.13. Baseline 13.80.
12. **Is 7.9 good compared with papers?** Not comparable: the features come from our evaluator CNN, not Inception.
13. **Precision vs recall here?** Precision ≈ 0.88 for all models (realistic samples). Recall 0.645 → 0.691 vs real 0.873, so the improvement is coverage, but some modes are still missed.
14. **Is the GAN memorising?** No. The mean NN pixel distance from generated images to train (7.47–7.92) is ≥ that from real test images to train (7.15). The nearest-neighbour figure shows the images are different too.
15. **What is TSTR?** Train on synthetic, test on real: 86.09% vs TRTR 90.46%.
16. **Biggest gain?** 10 images per class: 73.64 → 86.11 (+12.5), an upper bound because of leakage.
17. **Why does adding synthetic data hurt with full data?** The 50/50 batches dilute 60k real images with slightly off-distribution samples (−1.0).
18. **Why is the baseline better on TSTR?** FID ≠ usefulness. EMA samples are more typical, with fewer boundary examples. The gap is small but consistent.
19. **What does D loss ≈ 1.92 mean?** Hinge chance level is 2. D outputs ≈ 0 for both real and fake: either equilibrium or a too-weak D. Losses are not quality metrics.
20. **Hardest classes?** Shirt (0.715 class accuracy) and Coat (0.775). They are visually close to T-shirt and Pullover.
21. **How long did training take?** About 61 min per model on CPU, 20 epochs.
22. **How fast is inference?** About 20 ms for a few images on CPU. One forward pass.
23. **Where is the model at runtime?** In RAM inside the FastAPI process. It is loaded once at startup from `models/generator.pt` (env `MODEL_PATH`).
24. **What does truncation do?** It scales and clips z: < 1 means quality over diversity, > 1 the opposite.
25. **What would you do next?** Train the GAN only on the low-data subset (a leakage-free protocol), train longer on a GPU, use multiple GAN seeds, try a diffusion model for comparison, use Inception/CLIP FID for comparability, and use class-balanced filtering of synthetic samples.

---

## 6. Pre-viva checklist
**Tonight**
- [ ] **The project folder is not a git repo yet.** `git init`, commit (the `.gitignore` already excludes `.venv/ data/ runs/*/D.pt`), push to GitHub, and have the repo URL ready.
- [ ] Deploy on Render (DEPLOYMENT.md §2), confirm the log shows `[app] loaded generator ...`, and write the URL here: `https://________________.onrender.com`
- [ ] Re-read `REPORT.md` and `results/results_tables.md`. Open `results/figures/` (samples_comparison, training_curves, quality_metrics, downstream, truncation, interpolation, nearest_neighbours).
- [ ] Each student does at least 5 drills from §4 **by hand without AI**, then reverts them. Keep a clean backup copy of the folder.

**Morning (before 10:00)**
- [ ] **Wake the Render service** 2–5 minutes before (free services sleep after 15 min idle). Open it and click Generate once.
- [ ] Locally: double-click `run_app.bat` and open `http://localhost:8000` and `/docs`. This is the backup if Wi-Fi fails.
- [ ] Have these open in tabs: the live URL, the local app, `/docs`, VS Code with `app/main.py`, `gan/train_gan.py`, `gan/models.py`, `gan/evaluate.py` and `app/static/app.js`, plus the figures and the report.
- [ ] Commands ready:
  - `.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000`
  - `.venv\Scripts\python -m gan.evaluate`
  - the TestClient one-liner from §4

**Split (but both must know everything: D, E, F and G are individual)**
- Student 1 leads A (demo), C (deployment), and the backend code (`app/main.py`, the request trace).
- Student 2 leads B (UI and errors), the research results (metrics, downstream, caveats), and the training code (`train_gan.py`, `models.py`).
- Both: the D-loss 1.92 explanation, the leakage caveat, FID ≠ usefulness, the Z_DIM/checkpoint subtlety, and the `.detach()` and `eval()` drills.
