# Dockerfile - builds the web app (frontend + backend + model) into one container.
# Used by Hugging Face Spaces (Docker SDK) and works on Render / any Docker host.

FROM python:3.10-slim

# Hugging Face Spaces runs containers as a non-root user with uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/home/user/app/models/generator.pt \
    DEVICE=cpu \
    PORT=7860

WORKDIR /home/user/app

# 1) CPU-only PyTorch (~200 MB instead of ~2 GB for the CUDA build - free hosts have no GPU)
RUN pip install --no-cache-dir --user --upgrade pip && \
    pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 2) the rest of the dependencies
COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir --user -r requirements-deploy.txt

# 3) application code, trained weights and evaluation results
COPY --chown=user gan/ ./gan/
COPY --chown=user app/ ./app/
COPY --chown=user models/ ./models/
COPY --chown=user results/ ./results/

EXPOSE 7860

# ${PORT} lets platforms like Render choose the port; HF Spaces uses 7860.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
