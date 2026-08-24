# GPU image for the Arabic Legal RAG service.
#
# ## Why this is a CUDA image and not a slim CPU one
#
# The previous Dockerfile targeted a CPU-only Hugging Face Space. Measured, that
# target does not work: reranking 15 candidates costs **25.3s on CPU against
# 2.0s on GPU**, so a CPU deployment answers in ~40s. Every cheaper alternative
# was measured and each costs more than it saves —
#
#   * INT8 dynamic quantisation:  1.71x faster (28.6s -> 16.8s), but shifts
#     scores by up to 1.615, larger than the confidence gate's whole margin
#   * 5-candidate pool:           costs 6.1 pp recall@1
#   * no cross-encoder at all:    costs 24.9 pp recall@1
#
# So interactive use needs a GPU, and this image says so rather than shipping
# something that technically starts and is unusable.
#
# ## What is NOT baked in
#
# Indexes (~900MB) and the corpus are volume-mounted, not copied. They are
# reproducible from scripts/01-03 and would make the image unmanageable. The
# service reports `/readyz: false` with a readable reason if they are missing,
# rather than crash-looping.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    ALR_EMBED_DEVICE=cpu \
    OLLAMA_HOST=http://ollama:11434 \
    ALR_PROJECT_ROOT=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3-pip curl ca-certificates && \
    ln -sf /usr/bin/python3.10 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

# ALR_PROJECT_ROOT above must match this WORKDIR: config.py's path
# auto-detection works out where the repo root is by counting parent
# directories from its own file location, which only makes sense for a source
# checkout. A real (non-editable) pip install puts the package in
# site-packages, whose directory ancestry has nothing to do with where
# indexes/ and data/ actually live — it silently resolved to
# /usr/local/lib/python3.10 with no error, and only surfaced at /readyz.
WORKDIR /app

# Ubuntu 22.04 ships pip 22.0.2 and **setuptools 59.6.0**. PEP 621 — the
# `[project]` table this repo's pyproject.toml uses — only became supported in
# setuptools 61, so the older one ignores the whole table and builds an
# anonymous `UNKNOWN-0.0.0` wheel of 961 bytes. It does this with **exit code
# 0**, so the image builds "successfully" and then dies at runtime with
# `ModuleNotFoundError: No module named 'arabic_legal_rag'`.
#
# Upgrading here rather than relying on pip's build isolation to fetch a newer
# setuptools, because isolation is exactly what failed to save us.
RUN python -m pip install --no-cache-dir --upgrade "pip>=24" "setuptools>=68" wheel

# Dependencies first, so editing source does not invalidate the wheel layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/eval/ ./data/eval/

# Regular install, not editable.
#
# `-e .` was carried over from local development and is wrong here twice: the
# source is *copied* into the image rather than mounted, so there is nothing for
# an editable install to point back at, and it failed outright — pip's isolated
# build environment did not expose setuptools' PEP 660 `build_editable` hook,
# giving "build backend is missing the 'build_editable' hook".
#
# `--no-deps` because requirements.txt has already installed everything in the
# layer above. Without it pip re-resolves the dependency list in pyproject.toml
# and can pull a second, conflicting torch build on top of the CUDA one.
RUN pip install --no-cache-dir --no-deps .

# Fail the build if the package did not actually install.
#
# This check exists because the failure it catches was silent: a stale
# setuptools produced `UNKNOWN-0.0.0`, pip reported success, the image built
# green, and the container then crash-looped on ModuleNotFoundError. A build
# that cannot import what it just installed is broken, and should say so here
# rather than at 3am in a restart loop.
RUN python -c "import arabic_legal_rag, arabic_legal_rag.api.app as a; \
    print('package OK:', arabic_legal_rag.__file__); \
    print('routes:', len(a.app.routes))"

# Non-root: the process needs no write access outside the mounted cache.
RUN useradd -m -u 1000 app && mkdir -p /cache/huggingface && chown -R app /cache /app
USER app

EXPOSE 8000

# Liveness only. Readiness is /readyz, which stays false through the ~23s model
# warm-up — a cold first request costs 47.8s against 14.5s steady state, so an
# orchestrator should hold traffic until the models are resident.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "arabic_legal_rag.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-keep-alive", "75"]
