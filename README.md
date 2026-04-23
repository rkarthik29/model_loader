# HuggingFace → IBM COS | MPI Transfer

## Files
```
hf_to_cos_mpi.py   # MPI script (converted from notebook)
Dockerfile         # Container image with OpenMPI + all deps
```

---

## Local Run (no Docker)

```bash
pip install mpi4py huggingface_hub s3fs ibm-cos-sdk requests

mpirun -n 4 python hf_to_cos_mpi.py \
  --hf-model  "zai-org/GLM-5.1" \
  --hf-token  "hf_xxxx" \
  --cos-bucket "model-buckets-1234" \
  --cos-key    "<hmac-key>" \
  --cos-secret "<hmac-secret>" \
  --cos-prefix "models/glm5.1" \
  --chunk-mb 64 \
  --resume
```

All flags also read from env vars — see `python hf_to_cos_mpi.py --help`.

---

## Build & Push to IBM Container Registry

```bash
# Tag for ICR
IMAGE="us.icr.io/<your-namespace>/hf-to-cos-mpi:latest"

docker build -t $IMAGE .
ibmcloud cr login
docker push $IMAGE
```

---

## Deploy to IBM Code Engine (Batch Job)

Code Engine runs a single instance; MPI parallelism is **intra-container**
(all ranks share one pod). Set `NUM_RANKS` to your vCPU count.

```bash
# Create a job (first time)
ibmcloud ce job create \
  --name hf-to-cos-mpi \
  --image $IMAGE \
  --cpu 8 \
  --memory 32G \
  --maxexecutiontime 86400 \
  --env NUM_RANKS=8 \
  --env HF_MODEL="zai-org/GLM-5.1" \
  --env HF_TOKEN="hf_xxxx" \
  --env COS_BUCKET="model-buckets-1234" \
  --env COS_HMAC_KEY="<key>" \
  --env COS_HMAC_SECRET="<secret>" \
  --env COS_ENDPOINT="https://s3.us-south.cloud-object-storage.appdomain.cloud" \
  --env COS_PREFIX="models/glm5.1" \
  --env RESUME="true"

# Submit a run
ibmcloud ce jobrun submit --job hf-to-cos-mpi

# Watch logs
ibmcloud ce jobrun logs --follow --name hf-to-cos-mpi-xxxxx
```

> **Tip:** Store secrets in a Code Engine Secret and bind with
> `--env-from-secret` to avoid plaintext keys in job config.

---

## Resume Behavior

`RESUME=true` (default) scans the COS bucket at startup and skips any
files already present. Safe to re-run after a partial failure.
Set `RESUME=false` to force a full re-transfer.
