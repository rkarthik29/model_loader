#!/usr/bin/env python3
"""
HuggingFace → IBM COS | MPI Streaming Transfer
================================================
Run with:
    mpirun -n <NUM_RANKS> python hf_to_cos_mpi.py [options]

All settings can be passed as CLI args or environment variables.
"""

import argparse
import os
import sys
import time
import traceback

from mpi4py import MPI

# ── MPI Init ──────────────────────────────────────────────────────────────────
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def log(msg: str, force: bool = False):
    """Rank-0 logger (or any rank if force=True)."""
    if rank == 0 or force:
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}][rank{rank:02d}] {msg}", flush=True)


# ── CLI / Env Config ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Stream HuggingFace model files to IBM COS via MPI")
    p.add_argument("--hf-model",       default=os.environ.get("HF_MODEL",            "zai-org/GLM-5.1"))
    p.add_argument("--hf-token",       default=os.environ.get("HF_TOKEN",            ""))
    p.add_argument("--cos-bucket",     default=os.environ.get("COS_BUCKET",          "model-buckets-1234"))
    p.add_argument("--cos-endpoint",   default=os.environ.get("COS_ENDPOINT",        "https://s3.us-south.cloud-object-storage.appdomain.cloud"))
    p.add_argument("--cos-key",        default=os.environ.get("COS_HMAC_KEY",        "5c60c967b46445f89e2f2b2e1fd8009c"))
    p.add_argument("--cos-secret",     default=os.environ.get("COS_HMAC_SECRET",     "8e7a0434efa754b069923163831417e80f4da5dbcc78a64a"))
    p.add_argument("--cos-region",     default=os.environ.get("COS_REGION",          "us-south"))
    p.add_argument("--cos-prefix",     default=os.environ.get("COS_PREFIX",          ""))
    p.add_argument("--chunk-mb",       default=int(os.environ.get("CHUNK_SIZE_MB",   "64")),  type=int)
    p.add_argument("--max-retries",    default=int(os.environ.get("MAX_RETRIES",     "5")),   type=int)
    p.add_argument("--backoff-base",   default=int(os.environ.get("BACKOFF_BASE",    "2")),   type=int)
    p.add_argument("--resume",         action="store_true",
                   default=os.environ.get("RESUME", "true").lower() == "true",
                   help="Skip files already present in COS")
    return p.parse_args()


# ── Step 1 (rank 0): Fetch manifest from HuggingFace ─────────────────────────
def fetch_manifest(hf_model: str, hf_token: str) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi

    log(f"Fetching manifest for: {hf_model} ...")
    api = HfApi()
    file_list = [
        (item.rfilename, item.size or 0)
        for item in api.list_repo_tree(
            hf_model, recursive=True, token=hf_token or None
        )
        if hasattr(item, "size") and item.size is not None
    ]

    file_list = sorted(file_list, key=lambda x: x[1], reverse=False)
    total_bytes = sum(s for _, s in file_list)

    log(f"  Files      : {len(file_list)}")
    log(f"  Total size : {total_bytes / 1e9:.2f} GB")
    if file_list:
        largest = max(file_list, key=lambda x: x[1])
        log(f"  Largest    : {largest[0]}  ({largest[1]/1e9:.2f} GB)")
    return file_list


# ── Step 2 (rank 0, optional): Scan COS for existing files + sizes ────────────
def get_existing_cos_sizes(fs, bucket: str, prefix: str) -> dict[str, int]:
    """
    Returns {bare_filename: size_in_bytes} for every object already in COS.
    COS ETags are MD5-of-chunks and do NOT match HuggingFace SHA256, so
    size is the most reliable signal we have for a clean-copy check.
    """
    try:
        path = f"{bucket}/{prefix}".rstrip("/")
        entries = fs.glob(f"{path}/**", detail=True)   # detail=True → {path: info}
        strip   = f"{bucket}/{prefix}".rstrip("/") + "/"
        return {
            k.replace(strip, "", 1): v.get("size", 0)
            for k, v in entries.items()
        }
    except Exception as e:
        log(f"WARN: could not list COS keys for resume check: {e}")
        return {}


# ── Step 3: Build s3fs filesystem ─────────────────────────────────────────────
def make_fs(args):
    import s3fs
    return s3fs.S3FileSystem(
        key=args.cos_key,
        secret=args.cos_secret,
        endpoint_url=args.cos_endpoint,
        client_kwargs={"region_name": args.cos_region},
    )


# ── Step 4: Stream one file HF → COS ─────────────────────────────────────────
def stream_file(
    fname: str,
    fsize: int,
    hf_model: str,
    hf_token: str,
    fs,
    bucket: str,
    prefix: str,
    chunk_bytes: int,
    max_retries: int,
    backoff_base: int,
) -> dict:
    import requests

    hf_url = f"https://huggingface.co/{hf_model}/resolve/main/{fname}"
    cos_path = f"{bucket}/{prefix}/{fname}" if prefix else f"{bucket}/{fname}"
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(hf_url, headers=headers, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                written = 0
                with fs.open(cos_path, "wb") as dst:
                    for chunk in resp.iter_content(chunk_size=chunk_bytes):
                        if chunk:
                            dst.write(chunk)
                            written += len(chunk)
            return {"file": fname, "bytes": written, "status": "OK", "attempts": attempt}

        except Exception as exc:
            wait = backoff_base ** attempt
            log(f"  [attempt {attempt}/{max_retries}] {fname} failed: {exc}. Retry in {wait}s", force=True)
            if attempt == max_retries:
                return {"file": fname, "bytes": 0, "status": f"ERROR: {exc}", "attempts": attempt}
            time.sleep(wait)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Broadcast manifest from rank 0 ──────────────────────────────────────
    file_list = None
    cos_sizes: dict[str, int] = {}

    if rank == 0:
        file_list = fetch_manifest(args.hf_model, args.hf_token)

        if args.resume:
            fs0 = make_fs(args)
            cos_sizes = get_existing_cos_sizes(fs0, args.cos_bucket, args.cos_prefix)
            skip_count = sum(
                1 for f, s in file_list
                if f in cos_sizes and cos_sizes[f] == s
            )
            size_mismatch = sum(
                1 for f, s in file_list
                if f in cos_sizes and cos_sizes[f] != s
            )
            log(f"  Resume mode: {skip_count}/{len(file_list)} files match size in COS — will skip")
            if size_mismatch:
                log(f"  WARNING: {size_mismatch} file(s) exist in COS but size differs — will re-transfer")
        else:
            cos_sizes = {}
    file_list = comm.bcast(file_list, root=0)
    cos_sizes  = comm.bcast(cos_sizes, root=0)

    # ── Round-robin assignment: rank r handles indices r, r+N, r+2N, … ──────
    files_for_rank = [
        (fname, fsize)
        for i, (fname, fsize) in enumerate(file_list)
        if i % size == rank
    ]

    if args.resume:
        files_for_rank = [
            (f, s) for f, s in files_for_rank
            if not (f in cos_sizes and cos_sizes[f] == s)   # skip only if size matches
        ]

    log(f"  rank {rank}: assigned {len(files_for_rank)} files  "
        f"({sum(s for _,s in files_for_rank)/1e9:.2f} GB)", force=True)

    comm.Barrier()  # all ranks ready

    # ── Transfer ─────────────────────────────────────────────────────────────
    fs = make_fs(args)
    chunk_bytes = args.chunk_mb * 1024 * 1024
    results = []

    for idx, (fname, fsize) in enumerate(files_for_rank, 1):
        log(f"  [{idx}/{len(files_for_rank)}] {fname}  ({fsize/1e6:.1f} MB)", force=True)
        result = stream_file(
            fname, fsize,
            args.hf_model, args.hf_token,
            fs, args.cos_bucket, args.cos_prefix,
            chunk_bytes, args.max_retries, args.backoff_base,
        )
        results.append(result)
        status_icon = "✓" if result["status"] == "OK" else "✗"
        log(f"  {status_icon} {fname}  ({result['bytes']/1e6:.1f} MB transferred)", force=True)

    comm.Barrier()

    # ── Gather and summarise on rank 0 ───────────────────────────────────────
    all_results = comm.gather(results, root=0)

    if rank == 0:
        flat = [r for eng in all_results for r in eng]
        total_bytes  = sum(r["bytes"] for r in flat)
        errors       = [r for r in flat if not r["status"].startswith("OK")]
        skipped      = len(file_list) - len(flat)

        log("")
        log("═" * 60)
        log("Transfer Summary")
        log(f"  Files transferred : {len(flat)}")
        log(f"  Files skipped     : {skipped}  (already in COS)")
        log(f"  Total data        : {total_bytes/1e9:.2f} GB")
        log(f"  Errors            : {len(errors)}")
        if errors:
            log("  Failed files:")
            for e in errors:
                log(f"    {e['file']}: {e['status']}")
        log("═" * 60)

        if errors:
            sys.exit(1)


if __name__ == "__main__":
    main()