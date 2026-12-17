# Deployment Guide

The whole project is deployed as **one Docker container**: a FastAPI server that
(1) serves the web page (HTML/CSS/JS from `app/static/`) and (2) answers the
`/api/...` requests by running the trained PyTorch generator on CPU.

```
Files used for deployment
  Dockerfile               - how to build the container
  requirements-deploy.txt  - Python packages (torch is installed separately, CPU-only)
  .dockerignore            - keeps data/, runs/, .venv/ out of the image
  README_SPACE.md          - becomes README.md of the Hugging Face Space (contains the config header)
  app/                     - backend (main.py) + frontend (static/)
  gan/                     - model code (the app imports only gan/models.py -> no torchvision needed)
  models/generator.pt      - trained weights (REQUIRED)
  results/*.json           - evaluation metrics shown in the UI (optional but recommended)
```

Before deploying, make sure `models/generator.pt` exists and `results/` exists
(the Dockerfile copies both folders; create an empty `results/` folder if you have no metrics yet).

---

## 0. Run locally first

```bat
run_app.bat
```
or
```bat
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```
Open http://localhost:8000 (UI) and http://localhost:8000/docs (interactive API docs).

Optional local Docker test:
```bash
docker build -t gan-app .
docker run -p 7860:7860 gan-app        # then open http://localhost:7860
```

---

## 1. Hugging Face Spaces (NOTE: Docker Spaces now require a paid PRO plan - we use Render, section 2)

Free CPU Space: 2 vCPU, 16 GB RAM - far more than this ~1.1M-parameter generator needs.

1. Create an account at https://huggingface.co and go to **New -> Space**.
2. Name it (e.g. `gan-fashion-mnist`), choose **SDK: Docker** -> **Blank**, hardware **CPU basic (free)**, visibility Public.
3. Clone the empty Space repo (use an access token with *write* permission as password,
   created under Settings -> Access Tokens):
   ```bash
   git clone https://huggingface.co/spaces/<your-username>/gan-fashion-mnist
   cd gan-fashion-mnist
   ```
4. Copy the project files into it:
   ```bash
   cp -r ../nndl_research/app ../nndl_research/gan ../nndl_research/models ../nndl_research/results .
   cp ../nndl_research/Dockerfile ../nndl_research/requirements-deploy.txt ../nndl_research/.dockerignore .
   cp ../nndl_research/README_SPACE.md README.md       # the YAML header configures the Space
   ```
   (On Windows Explorer you can simply copy these folders/files by hand.)
5. **Do we need Git LFS for `generator.pt`?** Usually **no**. The generator has about
   376k parameters x 4 bytes = **~1.5 MB**, and Hugging Face only rejects plain-git files
   larger than **10 MB**, so:
   - if `models/generator.pt` is **< 10 MB** -> plain git is fine, no LFS needed;
   - if it is **>= 10 MB** -> track it with LFS (HF Space repos already include a `.gitattributes`
     that tracks `*.pt` with LFS, so usually nothing extra is required). To be safe:
     ```bash
     git lfs install
     git lfs track "*.pt"
     git add .gitattributes
     ```
   Check the size with `ls -lh models/generator.pt` (or file Properties on Windows).
6. Commit and push:
   ```bash
   git add .
   git commit -m "Deploy GAN synthetic image generator"
   git push
   ```
7. The Space page shows **Building** (installs torch, ~3-5 min) then **Running**.
   The app is live at `https://<your-username>-gan-fashion-mnist.hf.space`
   (and embedded on `https://huggingface.co/spaces/<your-username>/gan-fashion-mnist`).
8. Logs: Space page -> **Logs** tab. You should see
   `[app] loaded generator from /home/user/app/models/generator.pt ...`.

Environment variables can be changed in Space -> **Settings -> Variables and secrets**
(e.g. `MODEL_PATH`). Changing them restarts the Space.

Free Spaces go to sleep after ~48 h without visitors; the first visit wakes them (takes ~30 s).

---

## 2. Render.com (free web service) - the platform we deployed on

Fastest route: the repo contains `render.yaml`, so on Render choose **New -> Blueprint**, pick the GitHub repo and click **Apply**. Manual route:

1. Push the project (with `models/generator.pt` and `results/`) to a GitHub repository.
   Make sure `data/`, `runs/`, `.venv/` are not committed (add them to `.gitignore`).
2. On https://render.com: **New -> Web Service** -> connect the GitHub repo.
3. Runtime: **Docker** (Render detects the `Dockerfile`). Instance type: **Free**.
4. Environment variables (optional - the Dockerfile has defaults):
   `MODEL_PATH=/home/user/app/models/generator.pt`, `DEVICE=cpu`.
   Render sets `PORT` itself; our `CMD` uses `${PORT}`, so it just works.
5. Health check path: `/api/health`. Click **Create Web Service**.
6. URL: `https://<service-name>.onrender.com`.

Notes: the Render free tier has 512 MB RAM (enough for CPU inference of this small model) and
spins down after 15 min idle (first request then takes ~1 min to cold-start).

---

## 3. Explaining deployment in the viva

**Where are the frontend and backend hosted?**
In the *same* place: one FastAPI process inside one Docker container on Hugging Face Spaces.
FastAPI serves the static frontend files at `/` (`app.mount("/", StaticFiles(...))`) and the
JSON API at `/api/...`. Because the page and the API share the same origin, the JavaScript uses
relative URLs (`fetch("/api/generate")`) and works on localhost or on the public URL without
changes. CORS is still enabled (`allow_origins=["*"]`) so the API could also be called from a
frontend hosted somewhere else (e.g. GitHub Pages).

**Environment variables**

| Variable     | Default (Docker)                         | Purpose |
|--------------|------------------------------------------|---------|
| `MODEL_PATH` | `/home/user/app/models/generator.pt`     | which checkpoint to load |
| `DEVICE`     | `cpu`                                    | `cpu` or `cuda` (free hosts have no GPU) |
| `PORT`       | `7860`                                   | port uvicorn listens on (HF requires 7860; Render injects its own) |

Read in `app/main.py` with `os.environ.get("MODEL_PATH", default)`.

**How is the model served?**
- At startup, `load_generator()` rebuilds the `Generator` network and loads the trained weights
  from `generator.pt` into memory **once**, in `eval()` mode.
- Every request reuses that in-memory model: build noise `z` from the seed, build the label
  tensor, run one forward pass under `torch.no_grad()` on the CPU (a few ms for 64 images),
  convert the output to PNG, return it base64-encoded in JSON.
- **No external AI API** is called - the model runs in-process inside our own server.
- If the checkpoint is missing the server still starts, `/api/health` reports
  `model_loaded: false`, and generation endpoints return **503 Service Unavailable**.

**Handling invalid inputs**
- Client side: `app.js` checks ranges before sending (fast feedback).
- Server side (authoritative): Pydantic models with `Field(ge=..., le=...)` reject bad values
  with **422** and a readable `{"error": "..."}` message produced by a custom exception handler.
  Example: `num_images: 1000` -> `{"error": "Invalid input - num_images: Input should be less than or equal to 64"}`.
- 503 if the model is not loaded, 500 (generic message, details only in the server log) for anything unexpected.

**Request lifecycle (Generate button)**

```
 Browser (index.html + app.js)                 Docker container on HF Spaces
 ---------------------------------             ------------------------------------------------
 1. user picks class, N, seed, truncation
 2. app.js validates inputs
 3. fetch POST /api/generate  ---- HTTPS ---->  4. uvicorn receives the request
    {"class_id":7,"num_images":16,              5. FastAPI parses JSON into GenerateRequest
     "seed":42,"truncation":1.0}                   (Pydantic validation -> 422 if invalid)
                                                6. require_model() -> 503 if not loaded
                                                7. z = randn(16,100, seed) * truncation
                                                   labels = [7,7,...,7]
                                                8. G(z, labels) under torch.no_grad() on CPU
                                                   -> 16 images 32x32 in [-1,1]
                                                9. scale to 0..255, upscale to 128x128,
                                                   encode PNG -> base64 data URI
 11. app.js puts each data URI in an <img> <-- 10. JSON {images:[...], seed_used, class_name, time_ms}
     (or shows data.error in a red box)
```
