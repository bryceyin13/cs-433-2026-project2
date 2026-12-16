# syntax=docker/dockerfile:1
ARG CUDA121=nvidia/cuda:12.1.1-devel-ubuntu22.04
ARG CUDA124=nvidia/cuda:12.4.1-devel-ubuntu22.04
ARG RUNTIME=nvidia/cuda:12.4.1-base-ubuntu22.04

FROM mambaorg/micromamba:2.6.1 AS mamba

FROM ${CUDA121} AS build121
COPY --from=mamba /bin/micromamba /usr/local/bin/micromamba
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libegl-dev libgl-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 install-model /usr/local/bin/install-model
COPY offline_dinov2.py /opt/helpers/offline_dinov2.py
ENV CUDA_HOME=/usr/local/cuda \
    MAMBA_ROOT_PREFIX=/tmp/micromamba \
    TORCH_CUDA_ARCH_LIST=8.0 \
    FLASH_ATTN_CUDA_ARCHS=80 \
    FLASH_ATTENTION_FORCE_BUILD=FALSE \
    NVCC_THREADS=1

FROM build121 AS dinov2
ARG DINOV2_REF=7764ea0f912e53c92e82eb78a2a1631e92725fc8
RUN git init -q /opt/repos/dinov2 \
    && git -C /opt/repos/dinov2 fetch --depth 1 https://github.com/facebookresearch/dinov2.git "$DINOV2_REF" \
    && git -C /opt/repos/dinov2 checkout --detach FETCH_HEAD \
    && git -C /opt/repos/dinov2 rev-parse HEAD > /opt/repos/dinov2/SOURCE_COMMIT \
    && rm -rf /opt/repos/dinov2/.git

FROM build121 AS sam3d
ARG SAM3D_REF=f91db411c50efee93d8db7aeb323885650f6f722
ARG MAX_JOBS=4
RUN --mount=type=bind,source=sam3d-pip.sh,target=/tmp/sam3d-pip.sh \
    --mount=type=cache,id=vmr-sam3d-pip-linux-amd64,target=/var/cache/sam3d-pip,sharing=locked \
    /bin/bash /tmp/sam3d-pip.sh install-model sam3d "$SAM3D_REF"

FROM build121 AS trellis
ARG TRELLIS_REF=442aa1e1afb9014e80681d3bf604e8d728a86ee7
ARG MAX_JOBS=4
RUN install-model trellis "$TRELLIS_REF"

FROM ${CUDA124} AS trellis2
COPY --from=mamba /bin/micromamba /usr/local/bin/micromamba
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libegl-dev libgl-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=755 install-model /usr/local/bin/install-model
ENV CUDA_HOME=/usr/local/cuda \
    MAMBA_ROOT_PREFIX=/tmp/micromamba \
    TORCH_CUDA_ARCH_LIST=8.0 \
    FLASH_ATTN_CUDA_ARCHS=80 \
    FLASH_ATTENTION_FORCE_BUILD=FALSE \
    NVCC_THREADS=1
ARG TRELLIS2_REF=75fbf0183001ed9876c8dbb35de6b68552ee08bd
ARG MAX_JOBS=4
RUN install-model trellis2 "$TRELLIS2_REF"

FROM ${RUNTIME}
ARG LDAP_USERNAME=ke
ARG LDAP_GROUPNAME=imos
ARG LDAP_UID=308061
ARG LDAP_GID=79821
ARG UBUNTU_APT_MIRROR=https://archive.ubuntu.com/ubuntu
RUN <<'SH'
set -eu
sed -Ei \
    -e "s|https?://archive\.ubuntu\.com/ubuntu/?([[:space:]])|${UBUNTU_APT_MIRROR%/}\1|g" \
    -e 's|http://security\.ubuntu\.com/ubuntu|https://security.ubuntu.com/ubuntu|g' \
    /etc/apt/sources.list

# Refresh InRelease and package indexes together after a mirror sync error.
for attempt in 1 2 3; do
    rm -rf /var/lib/apt/lists/*
    if apt-get -o APT::Update::Error-Mode=any \
        -o Acquire::Retries=2 \
        -o Acquire::Languages=none \
        -o Acquire::https::No-Cache=true \
        update; then
        break
    fi
    if [ "$attempt" -eq 3 ]; then
        exit 100
    fi
    echo "APT update failed (attempt $attempt/3); refreshing indexes again." >&2
    sleep "$((attempt * 10))"
done

DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        ca-certificates gcc libc6-dev libegl1 libgl1 libgl1-mesa-dri \
        libglib2.0-0 libgomp1 libglu1-mesa libsm6 libusb-1.0-0 libxext6 libxrender1
rm -rf /var/lib/apt/lists/*
groupadd --gid "$LDAP_GID" "$LDAP_GROUPNAME"
useradd --uid "$LDAP_UID" --gid "$LDAP_GID" --create-home --shell /bin/bash "$LDAP_USERNAME"
SH
COPY --from=sam3d /opt/envs/sam3d /opt/envs/sam3d
COPY --from=sam3d /opt/repos/sam3d /opt/repos/sam3d
COPY --from=trellis /opt/envs/trellis /opt/envs/trellis
COPY --from=trellis /opt/repos/trellis /opt/repos/trellis
COPY --from=trellis2 /opt/envs/trellis2 /opt/envs/trellis2
COPY --from=trellis2 /opt/repos/trellis2 /opt/repos/trellis2
COPY --from=dinov2 /opt/repos/dinov2 /opt/repos/dinov2
COPY --from=build121 /opt/helpers/offline_dinov2.py /opt/helpers/offline_dinov2.py
COPY --from=trellis2 --chown=${LDAP_UID}:${LDAP_GID} /root/.flex_gemm/ /home/${LDAP_USERNAME}/.flex_gemm/
COPY --chmod=755 model-env /usr/local/bin/model-env
ENV HOME=/home/${LDAP_USERNAME} \
    PROJECT_ROOT=/workspace \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    XDG_CACHE_HOME=/tmp/3d-cache \
    TRITON_CACHE_DIR=/tmp/3d-cache/triton \
    TORCH_EXTENSIONS_DIR=/tmp/3d-cache/torch-extensions
USER ${LDAP_UID}:${LDAP_GID}
WORKDIR /opt
CMD ["bash"]
