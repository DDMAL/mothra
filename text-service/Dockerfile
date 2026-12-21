# 3.12: what requirements.txt is locked for. Not 3.13: htrflow 0.2.6 declares
# requires-python <3.13.
FROM python:3.12-slim
# git: needed because requirements install a VCS (git+https://) dependency.
# libgl1/libglib2.0-0: opencv-python (pulled in transitively by kraken/htrflow)
# needs these at import time on a slim base.
RUN apt-get update && apt-get install -y --no-install-recommends \
      git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# torch first: requirements.txt is a complete lock *except* torch/torchvision
# (see the repo root's lock-requirements.sh), so install the CPU-only build of
# the pair requirements.in pins -- this service always runs on CPU, no GPU is
# passed through. --no-deps on both installs: torch's own pure-Python deps
# (sympy, networkx, jinja2, filelock, fsspec, typing-extensions) are already in
# the lock, so nothing needs to come from download.pytorch.org but the two
# wheels. That also retires the old typing-extensions workaround, which only
# existed because pip used to resolve those deps against that index (whose
# typing_extensions metadata name fails pip's consistency check).
# Leaving torch unpinned here once let pip replace this CPU build with PyPI's
# CUDA one (kraken's torch<=2.14 vs the index's newer torch) -- ~3 GB of CUDA
# libraries in a CPU-only image.
RUN pip install --no-cache-dir --no-deps torch==2.14.0 torchvision==0.29.0 \
      --index-url https://download.pytorch.org/whl/cpu
# Copied after the torch layer so editing the lock doesn't re-version it (see
# landing-page/Dockerfile for why that matters).
COPY text-service/requirements.txt ./text-service/requirements.txt
# The lock includes volpiano-display-utilities as a pinned git URL (hence git
# above). `pip check` fails the build if the lock ever stops being complete.
RUN pip install --no-cache-dir --no-deps -r text-service/requirements.txt && pip check
# Tridis HTR recognition model — mothra-text's run_pipeline.py auto-discovers
# it via platformdirs' user_data_dir("htrmopo"), globbing for the exact
# filename "Tridis_Medieval_EarlyModern.mlmodel"; without it, text-finding
# silently runs in stub mode (segmentation/YOLO still work, OCR doesn't).
# Zenodo's record for this DOI currently serves the file as
# "Tridis_v2_Medieval_EarlyModern.mlmodel" — rename it in place so the
# auto-discovery glob (which doesn't know about "_v2_") still finds it,
# regardless of what Zenodo happens to name the file this time.
RUN htrmopo get 10.5281/zenodo.10788590 \
    && find /root/.local/share/htrmopo -name '*Tridis*Medieval*EarlyModern*.mlmodel' \
       -exec sh -c 'mv "$1" "$(dirname "$1")/Tridis_Medieval_EarlyModern.mlmodel"' _ {} \;
COPY text-service/ ./text-service/
COPY mothra-text/ ./mothra-text/
WORKDIR /app/text-service
EXPOSE 8002
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]