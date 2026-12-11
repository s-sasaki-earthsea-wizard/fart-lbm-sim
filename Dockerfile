# NOTE: The default is CUDA 12.8.1, not 12.4.1. CUDA 12.4 predates Blackwell
# (sm_120, RTX 50xx). Taichi bundles its own CUDA code generator and only needs
# libcuda from the host driver, so the smaller "base" image is sufficient.
ARG BASE_IMAGE=nvidia/cuda:12.8.1-base-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libsndfile1 libgl1 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 22.04 only packages Python 3.11.0~rc1, so install a release build with uv.
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
RUN uv venv --python 3.11 ${VIRTUAL_ENV}

COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --no-cache -r /tmp/requirements.txt

WORKDIR /workspace
