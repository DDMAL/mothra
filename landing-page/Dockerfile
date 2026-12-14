# ---- stage 1: frontend (tsc + vite) + embedded Neon.js editor ----
# Prerequisite: git submodules must be checked out before `docker build`
# (`git submodule update --init --recursive`) — `neon/` is a submodule and
# this stage's `npm run build` builds it as part of `build:neon`.
# node:22, not 20: Node 20 is EOL (04/2026), and pdfjs-dist 6.x / eslint 10
# declare engines >=22.13. Not 24 yet: neon/ still builds with webpack 4 +
# hard-source-webpack-plugin (hence --openssl-legacy-provider in build:neon),
# which upstream Neon only builds/tests on Node 22.
FROM node:22-slim AS frontend-build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# neon/webpack.config.js shells out to `git rev-parse --short HEAD` to embed
# a build version stamp. neon/'s real .git lives in the superproject's
# `.git/modules/`, outside this build context (context is landing-page/, not
# the repo root) — so we seed a throwaway repo just so that command
# succeeds. The embedded hash in a Docker-built image is synthetic, not the
# real commit; threading the real SHA in as a build-arg from CI (where full
# git history exists) would be the "real" fix if that watermark ever matters.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f neon/.git \
    && git -C neon init -q \
    && git -C neon -c user.email=docker@build -c user.name=docker commit --allow-empty -q -m init
# build:neon shells out to `npx yarn` — node:22-slim ships yarn 1.22, so npx
# resolves it locally rather than downloading one.
# CYPRESS_INSTALL_BINARY=0: neon/'s yarn install would otherwise download the
# ~500MB Cypress binary (a devDependency for Neon's own e2e suite) on every
# uncached build; nothing in this image runs Cypress.
RUN CYPRESS_INSTALL_BINARY=0 npm run build

# ---- stage 2: python runtime ----
# 3.12: what requirements.txt is locked for (numpy 2.5 needs >=3.12), and
# what text-service/paco/ic run too.
FROM python:3.12-slim AS runtime
# opencv (pulled in transitively by ultralytics) needs libGL/glib at import time
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# The NVIDIA container runtime reads NVIDIA_DRIVER_CAPABILITIES to decide which
# driver features to inject; "compute" is REQUIRED for CUDA. Without it you get
# nvidia-smi but cuInit -> CUDA_ERROR_NO_DEVICE. (Same gotcha as Rodan's GPU image.)
# Harmless on CPU-only nodes — torch just reports cuda unavailable and runs on CPU.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
# torch first, from the CUDA 12.6 index: requirements.txt deliberately leaves
# torch/torchvision (and PyPI torch's CUDA 13 runtime wheels) out, so the lock
# install below can't pull a second, mismatched CUDA stack -- keep these two
# pins equal to requirements.in's. cu126 ships sm_90/Hopper cubins (no PTX
# JIT) and is the newest CUDA 12 index carrying torch 2.14.x; torch 2.15 is
# cu132-only. CUDA runtime libs come from this wheel -- no CUDA base image
# needed; the host driver is injected by the k8s `nvidia` RuntimeClass. On
# CPU-only nodes this same image runs on CPU via the app's auto-device
# (torch.cuda.is_available() -> False).
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 \
      --index-url https://download.pytorch.org/whl/cu126
# Copied only now, AFTER the torch layer: that layer is ~3.8 GB, and anything
# above it that changes -- even a comment in the lock -- gives it a new digest,
# so every node re-pulls the whole thing (7-10+ min, enough to trip CI's 600s
# migration wait). Placed here, it only changes with the base image or the two
# torch pins above.
COPY scripts/requirements.txt ./scripts/requirements.txt
# --no-deps: requirements.txt is a complete lock (minus torch), so nothing
# needs resolving; `pip check` then fails the build if the lock ever stops
# being complete, instead of shipping an image with a missing import.
RUN pip install --no-cache-dir --no-deps -r scripts/requirements.txt && pip check
# staff-finding/ is a sibling repo dir, outside this build context (context is
# landing-page/, not the repo root) — provided via the "staff_finding"
# additional build context (docker-compose.yml's build.additional_contexts /
# build-images.yml's build-contexts input). staffline_stage.py imports its
# packaged modules (component_filter, fit_centerline, group_staves, ...)
# directly. Landed at /app/staff-finding so its own pyproject.toml's relative
# package-dir="scripts" mapping resolves the same way it does in a bare-metal
# checkout. .dockerignore there excludes large test-fixture/experiment dirs
# not needed at runtime.
# Non-editable: the whole source tree is already baked into the image via
# the COPY above regardless, so -e buys nothing at runtime (no live-edit
# workflow makes sense inside a built container) beyond an unnecessary
# editable-install pointer back at that same source tree.
COPY --from=staff_finding . /app/staff-finding/
RUN pip install --no-cache-dir /app/staff-finding
# pitch-finding/ is the DDMAL/Standalone-Pitch-Finder submodule, likewise a
# sibling of this build context -- provided via the "pitch_finding" additional
# build context. Only its scripts/ dir is copied: the repo also carries ~70MB
# of sample page images and debug renders that nothing at runtime reads.
#
# NOT pip-installed, unlike staff-finding: that repo carries its own
# pyproject.toml and this one doesn't (it's a prototype driven by its CLIs,
# with flat cross-imports like `import clef_rules`). pitch_stage.py puts this
# directory on sys.path instead, which is the same flat-module resolution its
# own CLIs rely on. PITCH_FINDING_DIR is how config.py finds it here -- the
# config.yaml default is a bare-metal-checkout-relative path, which this
# layout is deliberately not.
COPY --from=pitch_finding scripts/ /app/pitch-finding/scripts/
ENV PITCH_FINDING_DIR=/app/pitch-finding/scripts
# Prerequisite: `git lfs pull` before `docker build` — the medieval model
# checkpoints under scripts/assets/models/medieval/ are Git-LFS pointers
# until that's run, and this COPY would otherwise ship stub files.
COPY scripts/ ./scripts/
COPY --from=frontend-build /app/dist ./dist
COPY --from=frontend-build /app/public ./public
WORKDIR /app/scripts
EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]