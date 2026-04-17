# Enable BuildKit features
# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
# Updated for RTX 5090 (Blackwell is architecture 10.0)
ENV TORCH_CUDA_ARCH_LIST="10.0+PTX" 
ENV PATH="/opt/conda/bin:${PATH}"

# Mount apt caches to speed up repeated OS package installs
RUN --mount=type=cache,target=/var/cache/apt \
    --mount=type=cache,target=/var/lib/apt/lists \
    rm -f /etc/apt/apt.conf.d/docker-clean && \
    apt-get update && apt-get install -y --no-install-recommends \
    git ninja-build libglib2.0-0 libgl1-mesa-glx curl wget && \
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh

WORKDIR /workspace

# Mount conda cache
RUN --mount=type=cache,target=/opt/conda/pkgs \
    conda create -n human3r python=3.11 cmake -y

SHELL ["conda", "run", "-n", "human3r", "/bin/bash", "-c"]

# Mount conda cache again for the heavy Nvidia packages
RUN --mount=type=cache,target=/opt/conda/pkgs \
    conda install -c nvidia cuda-toolkit -y && \
    conda install 'llvm-openmp<16' -y && \
    conda install -c conda-forge gcc_linux-64 gxx_linux-64 -y

RUN git clone --recursive https://github.com/fanegg/Human3R.git
WORKDIR /workspace/Human3R

# Mount pip cache so massive PyTorch wheels aren't redownloaded
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu132

# Mount pip cache for the requirements
RUN --mount=type=cache,target=/root/.cache/pip \
    sed -i '/chumpy/d' requirements.txt && \
    pip install -r requirements.txt && \
    pip install --no-build-isolation git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17

RUN sed -i 's/tokens.type()/tokens.scalar_type()/g' src/croco/models/curope/kernels.cu && \
    cd src/croco/models/curope && python setup.py build_ext --inplace

CMD ["conda", "run", "-n", "human3r", "/bin/bash"]