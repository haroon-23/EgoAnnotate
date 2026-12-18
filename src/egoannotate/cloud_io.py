"""Cloud-native streaming delivery & SHA-256 manifests for S3, R2, GCS, and file:// URIs."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_cloud_uri(uri: str) -> tuple[str, str, str]:
    p = urlparse(uri)
    sc = p.scheme.lower()
    if sc not in ("s3", "r2", "gs", "file"):
        raise ValueError(f"Unsupported cloud URI scheme: {sc}")
    return (sc, "", p.path) if sc == "file" else (sc, p.netloc, p.path.lstrip("/"))

def build_sync_manifest(local_dir: Path, destination_uri: str) -> dict[str, Any]:
    root = Path(local_dir).resolve()
    sc, bucket, prefix = parse_cloud_uri(destination_uri)
    files, total = [], 0
    for fp in sorted(root.rglob("*")):
        if not fp.is_file(): continue
        rel, sz = fp.relative_to(root).as_posix(), fp.stat().st_size
        total += sz
        key = f"{prefix.rstrip('/')}/{rel}" if prefix else rel
        tgt = str(Path(prefix) / rel) if sc == "file" else f"{sc}://{bucket}/{key}"
        files.append({"rel_path": rel, "size_bytes": sz, "sha256": _sha256_file(fp), "target_uri": tgt})
    return {"schema": "egoannotate_cloud_sync_v1", "source_dir": str(root), "destination_uri": destination_uri,
            "scheme": sc, "bucket": bucket, "prefix": prefix, "total_files": len(files), "total_bytes": total, "files": files}

def sync_directory_to_cloud(local_dir: Path, destination_uri: str, *, dry_run: bool = False) -> dict[str, Any]:
    manifest = build_sync_manifest(local_dir, destination_uri)
    sc = manifest["scheme"]
    if dry_run:
        return {**manifest, "executed": False, "dry_run": True, "uploaded_files": 0}
    root, uploaded = Path(local_dir).resolve(), 0
    if sc == "file":
        dst_root = Path(manifest["prefix"]).resolve()
        for e in manifest["files"]:
            dst = dst_root / e["rel_path"]; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / e["rel_path"], dst); uploaded += 1
        (dst_root / "cloud_sync_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {**manifest, "executed": True, "dry_run": False, "uploaded_files": uploaded}
    if sc in ("s3", "r2"):
        ep = os.environ.get("R2_ENDPOINT_URL") if sc == "r2" else os.environ.get("S3_ENDPOINT_URL")
        try:
            import boto3  # type: ignore[import-not-found]
            cli = boto3.client("s3", endpoint_url=ep)
            for e in manifest["files"]:
                k = f"{manifest['prefix'].rstrip('/')}/{e['rel_path']}" if manifest["prefix"] else e["rel_path"]
                cli.upload_file(str(root / e["rel_path"]), manifest["bucket"], k); uploaded += 1
        except ImportError:
            aws = shutil.which("aws")
            if not aws: raise RuntimeError("Install boto3 or aws CLI for s3:///r2:// upload.")
            cmd = [aws, "s3", "sync", str(root), f"s3://{manifest['bucket']}/{manifest['prefix'].lstrip('/')}"]
            if ep: cmd.extend(["--endpoint-url", ep])
            subprocess.run(cmd, check=True); uploaded = manifest["total_files"]
        return {**manifest, "executed": True, "dry_run": False, "uploaded_files": uploaded}
    try:
        from google.cloud import storage  # type: ignore[import-not-found]
        bkt = storage.Client().bucket(manifest["bucket"])
        for e in manifest["files"]:
            k = f"{manifest['prefix'].rstrip('/')}/{e['rel_path']}" if manifest["prefix"] else e["rel_path"]
            bkt.blob(k).upload_from_filename(str(root / e["rel_path"])); uploaded += 1
    except ImportError:
        gsutil = shutil.which("gsutil")
        if not gsutil: raise RuntimeError("Install google-cloud-storage or gsutil for gs:// upload.")
        subprocess.run([gsutil, "-m", "rsync", "-r", str(root), destination_uri], check=True); uploaded = manifest["total_files"]
    return {**manifest, "executed": True, "dry_run": False, "uploaded_files": uploaded}


def is_cloud_uri(value: str) -> bool:
    s = str(value).strip().lower()
    return s.startswith(("s3://", "r2://", "gs://", "file://"))


def download_cloud_uri_to_local(source_uri: str, local_dir: Path) -> dict[str, Any]:
    """Download an s3://, r2://, gs://, or file:// prefix/object into local_dir for direct cloud-native ingest."""
    sc, bucket, prefix = parse_cloud_uri(source_uri)
    dst_root = Path(local_dir).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    if sc == "file":
        src_p = Path(prefix).resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"Cloud file:// source not found: {src_p}")
        if src_p.is_file():
            tgt = dst_root / src_p.name
            shutil.copy2(src_p, tgt)
            downloaded.append(str(tgt))
        else:
            for fp in sorted(src_p.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(src_p)
                    tgt = dst_root / rel
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, tgt)
                    downloaded.append(str(tgt))
        return {"scheme": sc, "source_uri": source_uri, "local_dir": str(dst_root), "files": downloaded}
    if sc in ("s3", "r2"):
        ep = os.environ.get("R2_ENDPOINT_URL") if sc == "r2" else os.environ.get("S3_ENDPOINT_URL")
        try:
            import boto3  # type: ignore[import-not-found]
            cli = boto3.client("s3", endpoint_url=ep)
            paginator = cli.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents") or []:
                    key = str(obj["Key"])
                    if key.endswith("/"):
                        continue
                    rel_s3 = key[len(prefix):].lstrip("/") if prefix and key.startswith(prefix) else Path(key).name
                    tgt = dst_root / (rel_s3 or Path(key).name)
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    cli.download_file(bucket, key, str(tgt))
                    downloaded.append(str(tgt))
        except ImportError:
            aws = shutil.which("aws")
            if not aws:
                raise RuntimeError("Install boto3 or aws CLI for s3:///r2:// ingest.")
            cmd = [aws, "s3", "sync", f"s3://{bucket}/{prefix.lstrip('/')}", str(dst_root)]
            if ep:
                cmd.extend(["--endpoint-url", ep])
            subprocess.run(cmd, check=True)
            downloaded = [str(p) for p in sorted(dst_root.rglob("*")) if p.is_file()]
        return {"scheme": sc, "source_uri": source_uri, "local_dir": str(dst_root), "files": downloaded}
    try:
        from google.cloud import storage  # type: ignore[import-not-found]
        bkt = storage.Client().bucket(bucket)
        for blob in bkt.list_blobs(prefix=prefix):
            if blob.name.endswith("/"):
                continue
            rel_gcs = blob.name[len(prefix):].lstrip("/") if prefix and blob.name.startswith(prefix) else Path(blob.name).name
            tgt = dst_root / (rel_gcs or Path(blob.name).name)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(tgt))
            downloaded.append(str(tgt))
    except ImportError:
        gsutil = shutil.which("gsutil")
        if not gsutil:
            raise RuntimeError("Install google-cloud-storage or gsutil for gs:// ingest.")
        subprocess.run([gsutil, "-m", "rsync", "-r", source_uri, str(dst_root)], check=True)
        downloaded = [str(p) for p in sorted(dst_root.rglob("*")) if p.is_file()]
    return {"scheme": sc, "source_uri": source_uri, "local_dir": str(dst_root), "files": downloaded}
