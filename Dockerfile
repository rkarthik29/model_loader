# ── Base: Python 3.11 slim (Debian-based for apt) ────────────────────────────
FROM python:3.11-slim

LABEL maintainer="karthik.narayanan@ibm.com"
LABEL description="HuggingFace → IBM COS MPI streaming transfer"

# ── System packages: OpenMPI + build tools ────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenmpi-dev \
        openmpi-bin \
        libopenmpi3 \
        openssh-client \
        openssh-server \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Python packages ───────────────────────────────────────────────────────────
# Install mpi4py built against the system OpenMPI above
RUN pip install --no-cache-dir \
        mpi4py \
        huggingface_hub \
        s3fs \
        ibm-cos-sdk \
        requests \
        boto3 \
        tqdm

# ── App setup ─────────────────────────────────────────────────────────────────
WORKDIR /app
COPY hf_to_cos_mpi.py /app/hf_to_cos_mpi.py

# ── Non-root user (Code Engine requirement) ───────────────────────────────────
RUN useradd -m -u 1001 appuser && chown -R appuser /app
USER 1001

# ── Environment defaults (override at runtime via --env or a Secret) ──────────
ENV HF_MODEL=""
ENV HF_TOKEN=""
ENV COS_BUCKET=""
ENV COS_ENDPOINT="https://s3.us-south.cloud-object-storage.appdomain.cloud"
ENV COS_HMAC_KEY=""
ENV COS_HMAC_SECRET=""
ENV COS_REGION="us-south"
ENV COS_PREFIX=""
ENV CHUNK_SIZE_MB="64"
ENV MAX_RETRIES="5"
ENV RESUME="true"

# ── Entrypoint: mpirun inside the container ───────────────────────────────────
# NUM_RANKS defaults to 4 — override with -e NUM_RANKS=8 at job create time
ENV NUM_RANKS="4"

ENTRYPOINT ["/bin/sh", "-c", \
  "mpirun --allow-run-as-root -n ${NUM_RANKS} python /app/hf_to_cos_mpi.py"]
