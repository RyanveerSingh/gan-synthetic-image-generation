# GAN-Based Synthetic Image Data Generation

Conditional GAN pipeline that generates labelled synthetic **Fashion-MNIST** images (10 clothing classes),
evaluates their **quality**, **diversity** and **usefulness for downstream classifier training**, and serves
the generator through a **FastAPI web app** deployed on Render.com (Docker).

## Project structure

```
gan/
  models.py        Generator, Discriminator (concat / projection), SmallCNN classifier
  data.py          Fashion-MNIST loading, 28->32 padding, [-1,1] normalisation
  train_gan.py     GAN training loop (baseline: BCE+concat, improved: SN+hinge+projection+TTUR+EMA)
  evaluate.py      FID, classifier score, class accuracy, precision/recall, diversity, memorisation
  downstream.py    TRTR / TSTR / low-data augmentation experiments
  make_figures.py  All figures + results/results_tables.md
app/
  main.py          FastAPI backend (REST API + serves the frontend)
  static/          index.html, style.css, app.js (plain HTML/JS frontend)
models/generator.pt   trained generator served by the app (improved model, EMA weights)
runs/                 checkpoints, training histories, per-epoch sample grids
results/              metrics.json, downstream.json, figures/, results_tables.md
Dockerfile, requirements-deploy.txt, README_SPACE.md, DEPLOYMENT.md   deployment
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Reproduce the research

```bash
run_pipeline.bat
```
or step by step:
```bash
.venv\Scripts\python -m gan.train_gan --variant baseline --epochs 20
.venv\Scripts\python -m gan.train_gan --variant improved --epochs 20
.venv\Scripts\python -m gan.evaluate
.venv\Scripts\python -m gan.downstream --seeds 3
.venv\Scripts\python -m gan.make_figures
copy runs\improved\G_ema.pt models\generator.pt
```
Training ran on CPU (`OMP_NUM_THREADS=5`), about 60 minutes per GAN. A CUDA GPU is used automatically when one is available.

## Run the web app

```bash
run_app.bat            # http://127.0.0.1:8000   (API docs at /docs)
```

## Deploy

**Live demo:** https://gan-synthetic-fashion.onrender.com (free tier: first request after idle takes ~1 min)

See [DEPLOYMENT.md](DEPLOYMENT.md) (Render.com with Docker; `render.yaml` blueprint included).

## Results

See `results/results_tables.md` and `results/figures/`, and the full report in `REPORT.md`.
