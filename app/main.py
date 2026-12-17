"""
app/main.py - FastAPI backend for the GAN synthetic image generator.

What this file does
-------------------
1. Loads the trained conditional GAN generator ONCE when the server starts
   (weights are kept in memory; every request reuses the same model).
2. Exposes a small JSON REST API under /api/... that the web page calls.
3. Serves the frontend (app/static/index.html, style.css, app.js) at "/".

So ONE process / ONE container hosts both the frontend and the backend.

Run locally:
    uvicorn app.main:app --port 8000          (from the project root)

Environment variables (all optional):
    MODEL_PATH  path to the generator checkpoint   (default: models/generator.pt)
    DEVICE      "cpu" or "cuda"                    (default: cpu)
    PORT        only used by the Dockerfile / hosting platform to pick the port
"""
import base64
import csv
import io
import json
import os
import sys
import time
import zipfile
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

# Make "import gan..." work no matter which folder uvicorn is started from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# We only import the network definition (gan/models.py needs nothing but torch).
# gan/data.py and gan/train_gan.py are NOT imported because they pull in torchvision
# and the dataset code, which the web server does not need -> smaller, simpler deployment.
from gan.models import Generator  # noqa: E402

# Same order as gan/data.py CLASS_NAMES (label index -> name) - the order the GAN was trained with.
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_generator(path, device="cpu"):
    """
    Rebuild the Generator and load the trained weights (same logic as gan/train_gan.py).
    Checkpoint format: {"state_dict": ..., "meta": {"z_dim", "num_classes", "ngf", "variant"}}
    """
    ckpt = torch.load(path, map_location=device)
    meta = ckpt["meta"]
    G = Generator(meta["z_dim"], meta["num_classes"], meta["ngf"]).to(device)
    G.load_state_dict(ckpt["state_dict"])
    G.eval()   # inference mode: BatchNorm uses its saved running statistics
    return G, meta


# ----------------------------------------------------------------------------- config
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(ROOT, "models", "generator.pt"))
DEVICE = os.environ.get("DEVICE", "cpu")
RESULTS_DIR = os.path.join(ROOT, "results")
STATIC_DIR = os.path.join(ROOT, "app", "static")

DISPLAY_SIZE = 128        # generated images are 32x32; we upscale them so they are visible
MAX_IMAGES = 64           # max images per /api/generate request
MAX_DOWNLOAD = 500        # max images in one zip download
NUM_CLASSES = len(CLASS_NAMES)

# ----------------------------------------------------------------------------- model loading
# The generator is loaded a single time at import/startup. If the file is missing
# the server still starts (so the web page and /api/health work) but generation
# endpoints answer 503 "model not loaded".
G = None
META = {}
LOAD_ERROR = None
try:
    G, META = load_generator(MODEL_PATH, DEVICE)   # G is already in eval() mode
    Z_DIM = META.get("z_dim", 100)
    print(f"[app] loaded generator from {MODEL_PATH} (variant={META.get('variant')}, device={DEVICE})")
except Exception as e:  # file missing, corrupted, wrong format...
    LOAD_ERROR = f"{type(e).__name__}: {e}"
    Z_DIM = 100
    print(f"[app] WARNING: could not load generator from {MODEL_PATH}: {LOAD_ERROR}")

# ----------------------------------------------------------------------------- app + middleware
app = FastAPI(
    title="GAN Synthetic Image Generator",
    description="Conditional GAN trained on Fashion-MNIST. Generates labelled synthetic images.",
    version="1.0",
)

# CORS = which other websites may call this API from a browser.
# "*" allows everyone. That is fine here because the API is public and read-only
# (no logins, no cookies). If the frontend were hosted elsewhere (e.g. GitHub Pages)
# this is what lets it call the backend. To restrict: allow_origins=["https://my-site.com"].
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------------- error handling
# All errors are returned as {"error": "<readable message>"} so the frontend can
# simply show data.error to the user.

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """422: the request body / query did not match the Pydantic model (wrong type, out of range...)."""
    messages = []
    for err in exc.errors():
        if err.get("type") == "json_invalid":          # body is not valid JSON at all
            messages.append("request body is not valid JSON")
            continue
        # err["loc"] is e.g. ("body", "num_images") -> we show just "num_images"
        field = ".".join(str(p) for p in err["loc"] if p not in ("body", "query"))
        messages.append(f"{field or 'request'}: {err['msg']}")
    return JSONResponse(status_code=422, content={"error": "Invalid input - " + "; ".join(messages),
                                                  "details": messages})


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    """Errors we raise ourselves with raise HTTPException(status, "message")."""
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    """500: anything unexpected. We log it and send a short message (no stack trace to users)."""
    print(f"[app] unexpected error on {request.url.path}: {exc!r}")
    return JSONResponse(status_code=500, content={"error": f"Internal server error: {type(exc).__name__}"})


# ----------------------------------------------------------------------------- request schemas
# Field(...) constraints = server-side validation. ge = ">=", le = "<=".
# FastAPI automatically answers 422 if a request breaks these rules.

class GenerateRequest(BaseModel):
    class_id: Optional[int] = Field(None, ge=0, le=NUM_CLASSES - 1, description="Class index 0-9")
    class_name: Optional[str] = Field(None, description="Alternative to class_id, e.g. 'Sneaker'")
    num_images: int = Field(16, ge=1, le=MAX_IMAGES, description="How many images to generate")
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1, description="Random seed (same seed = same images)")
    truncation: float = Field(1.0, ge=0.1, le=2.0, description="Noise scale: <1 = cleaner, >1 = more varied")


class InterpolateRequest(BaseModel):
    class_id: int = Field(..., ge=0, le=NUM_CLASSES - 1)
    seed_a: int = Field(..., ge=0, le=2**31 - 1)
    seed_b: int = Field(..., ge=0, le=2**31 - 1)
    steps: int = Field(8, ge=2, le=16, description="Number of images along the path from A to B")


class GenerateAllRequest(BaseModel):
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    per_class: int = Field(8, ge=1, le=10, description="Images per class (one row per class)")
    truncation: float = Field(1.0, ge=0.1, le=2.0)


# ----------------------------------------------------------------------------- helpers
def require_model():
    """Raise 503 Service Unavailable if the generator could not be loaded."""
    if G is None:
        raise HTTPException(503, f"Model not loaded ({LOAD_ERROR}). Check MODEL_PATH.")


def resolve_class(class_id: Optional[int], class_name: Optional[str]) -> int:
    """Accept either a class id (0-9) or a class name (case-insensitive)."""
    if class_id is not None:
        return class_id
    if class_name is not None:
        lookup = {n.lower(): i for i, n in enumerate(CLASS_NAMES)}
        if class_name.strip().lower() in lookup:
            return lookup[class_name.strip().lower()]
        raise HTTPException(422, f"Unknown class_name '{class_name}'. Valid names: {', '.join(CLASS_NAMES)}")
    raise HTTPException(422, "Provide either class_id (0-9) or class_name.")


def pick_seed(seed: Optional[int]) -> int:
    """If the user gave no seed, pick a random one (and return it so they can reproduce it)."""
    return seed if seed is not None else int(np.random.randint(0, 2**31 - 1))


def sample_noise(n: int, seed: int, truncation: float = 1.0) -> torch.Tensor:
    """
    Draw n noise vectors z ~ N(0, I) with a fixed seed, then apply truncation.

    TRUNCATION TRICK (quality vs diversity trade-off):
      * z values far from 0 are "unusual" inputs the generator rarely saw well,
        so they tend to produce stranger / lower-quality images.
      * truncation < 1  -> shrink z towards 0 (and clip extremes): images become
        cleaner and more "typical" but LESS diverse (they all look alike).
      * truncation = 1  -> normal sampling, the distribution used in training.
      * truncation > 1  -> stretch z: MORE diversity but more artefacts.
    """
    gen = torch.Generator().manual_seed(seed)              # CPU RNG -> same result on any machine
    z = torch.randn(n, Z_DIM, generator=gen)
    z = z * truncation
    if truncation < 1.0:
        z = z.clamp(-2 * truncation, 2 * truncation)       # also clip rare extreme values
    return z


@torch.no_grad()   # inference only: no gradients -> faster and less memory
def run_generator(z: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """z [N, Z_DIM] + labels [N] -> uint8 images [N, 32, 32] in 0..255."""
    imgs = G(z.to(DEVICE), labels.to(DEVICE))              # [N, 1, 32, 32], values in [-1, 1]
    imgs = (imgs.clamp(-1, 1) + 1) / 2 * 255               # map [-1, 1] -> [0, 255]
    return imgs.squeeze(1).round().byte().cpu().numpy()


def to_png_bytes(arr: np.ndarray, size: Optional[int] = None) -> bytes:
    """uint8 grayscale array -> PNG bytes (optionally upscaled with nearest-neighbour = crisp pixels)."""
    img = Image.fromarray(arr)  # 2-D uint8 array -> grayscale "L" image
    if size is not None:
        img = img.resize((size, size), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def to_data_uri(png: bytes) -> str:
    """PNG bytes -> 'data:image/png;base64,...' string the browser can put directly in <img src>."""
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_grid(imgs: np.ndarray, ncols: int, cell: int = 64, pad: int = 2) -> bytes:
    """Arrange N images into one grid PNG (rows of ncols)."""
    n = len(imgs)
    nrows = (n + ncols - 1) // ncols
    canvas = Image.new("L", (ncols * (cell + pad) + pad, nrows * (cell + pad) + pad), color=40)
    for i, a in enumerate(imgs):
        tile = Image.fromarray(a).resize((cell, cell), Image.NEAREST)
        r, c = divmod(i, ncols)
        canvas.paste(tile, (pad + c * (cell + pad), pad + r * (cell + pad)))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    """Quick check used by the UI header and by the hosting platform."""
    return {
        "status": "ok",
        "model_loaded": G is not None,
        "variant": META.get("variant"),
        "device": DEVICE,
        "model_path": os.path.relpath(MODEL_PATH, ROOT) if MODEL_PATH.startswith(ROOT) else MODEL_PATH,
        "error": LOAD_ERROR,
    }


@app.get("/api/classes")
def classes():
    """The 10 Fashion-MNIST classes the generator can draw."""
    return [{"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)]


@app.post("/api/generate")
def generate(req: GenerateRequest):
    """Generate num_images images of ONE class."""
    require_model()
    class_id = resolve_class(req.class_id, req.class_name)
    seed = pick_seed(req.seed)

    t0 = time.time()
    z = sample_noise(req.num_images, seed, req.truncation)
    labels = torch.full((req.num_images,), class_id, dtype=torch.long)   # same label for every image
    imgs = run_generator(z, labels)
    ms = (time.time() - t0) * 1000

    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "seed_used": seed,
        "truncation": req.truncation,
        "images": [to_data_uri(to_png_bytes(a, DISPLAY_SIZE)) for a in imgs],
        "grid": to_data_uri(make_grid(imgs, ncols=min(8, len(imgs)))),
        "time_ms": round(ms, 1),
    }


@app.post("/api/interpolate")
def interpolate(req: InterpolateRequest):
    """
    Latent-space interpolation: walk in a straight line from noise z_A (seed_a)
    to noise z_B (seed_b) and generate an image at each step.
    Smooth changes = the generator learned a continuous latent space
    (it is not just memorising training images).
    """
    require_model()
    t0 = time.time()
    z_a = sample_noise(1, req.seed_a)
    z_b = sample_noise(1, req.seed_b)
    alphas = torch.linspace(0, 1, req.steps).unsqueeze(1)        # [steps, 1] from 0 to 1
    z = (1 - alphas) * z_a + alphas * z_b                         # linear interpolation
    labels = torch.full((req.steps,), req.class_id, dtype=torch.long)
    imgs = run_generator(z, labels)
    return {
        "class_name": CLASS_NAMES[req.class_id],
        "images": [to_data_uri(to_png_bytes(a, DISPLAY_SIZE)) for a in imgs],
        "grid": to_data_uri(make_grid(imgs, ncols=req.steps)),
        "time_ms": round((time.time() - t0) * 1000, 1),
    }


@app.post("/api/generate_all")
def generate_all(req: GenerateAllRequest):
    """One row per class (10 rows x per_class columns) - shows the generator covers every class."""
    require_model()
    seed = pick_seed(req.seed)
    t0 = time.time()
    n = NUM_CLASSES * req.per_class
    z = sample_noise(n, seed, req.truncation)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(req.per_class)   # 0,0,..,1,1,..,9
    imgs = run_generator(z, labels)
    return {
        "seed_used": seed,
        "per_class": req.per_class,
        "class_names": CLASS_NAMES,
        "grid": to_data_uri(make_grid(imgs, ncols=req.per_class)),
        "time_ms": round((time.time() - t0) * 1000, 1),
    }


@app.get("/api/metrics")
def metrics():
    """Return the offline evaluation results (produced by gan/evaluate.py and gan/downstream.py)."""
    out = {"available": False}
    for key, fname in (("metrics", "metrics.json"), ("downstream", "downstream.json")):
        path = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    out[key] = json.load(f)
                out["available"] = True
            except (json.JSONDecodeError, OSError) as e:
                out[key] = None
                out[f"{key}_error"] = f"Could not read {fname}: {e}"
        else:
            out[key] = None
    if not out["available"]:
        out["message"] = "Evaluation results not available yet (run gan/evaluate.py and gan/downstream.py)."
    return out


@app.get("/api/download")
def download(
    class_id: Optional[int] = Query(None, ge=0, le=NUM_CLASSES - 1,
                                    description="One class 0-9, or leave empty for ALL classes"),
    num_images: int = Query(100, ge=1, le=MAX_DOWNLOAD, description="Total number of images"),
    seed: Optional[int] = Query(None, ge=0, le=2**31 - 1),
):
    """
    Export a labelled synthetic dataset as a .zip:
        images/00000_label7_Sneaker.png ...
        labels.csv   (filename,label,class_name)
    If class_id is empty, images are spread evenly over all 10 classes.
    This is the real "synthetic data generation" use case: the zip can be used
    directly to train / augment another classifier.
    """
    require_model()
    seed = pick_seed(seed)
    if class_id is None:
        labels = torch.arange(num_images) % NUM_CLASSES          # balanced over all classes
    else:
        labels = torch.full((num_images,), class_id, dtype=torch.long)
    z = sample_noise(num_images, seed)
    imgs = run_generator(z, labels)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        rows = [("filename", "label", "class_name")]
        for i, (a, y) in enumerate(zip(imgs, labels.tolist())):
            safe = CLASS_NAMES[y].replace("/", "-").replace(" ", "_")
            name = f"images/{i:05d}_label{y}_{safe}.png"
            zf.writestr(name, to_png_bytes(a))                  # native 32x32 resolution
            rows.append((name, y, CLASS_NAMES[y]))
        csv_buf = io.StringIO()
        csv.writer(csv_buf).writerows(rows)
        zf.writestr("labels.csv", csv_buf.getvalue())
    buf.seek(0)

    tag = "all" if class_id is None else f"class{class_id}"
    return StreamingResponse(
        buf, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="synthetic_{tag}_{num_images}_seed{seed}.zip"'},
    )


# ----------------------------------------------------------------------------- frontend
# Mounted LAST so the /api/... routes above take priority.
# html=True -> visiting "/" returns static/index.html.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
