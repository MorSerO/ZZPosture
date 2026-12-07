"""Download public weights to the project, with an auditable local hash lock."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import threading
import zipfile
from pathlib import Path
from urllib.parse import quote

import requests
from tqdm import tqdm

_CLIENTS = threading.local()
_USE_DIRECT = False


def http_session(direct=False):
    key = "direct" if direct else "configured"
    client = getattr(_CLIENTS, key, None)
    if client is None:
        client = requests.Session()
        client.trust_env = not direct
        setattr(_CLIENTS, key, client)
    return client


def public_get(url, **kwargs):
    """Use the user's proxy normally; try direct if its local endpoint is down.

    Only public checkpoint URLs are passed here. No global proxy settings change.
    """
    global _USE_DIRECT
    if _USE_DIRECT:
        return http_session(direct=True).get(url, **kwargs)
    try:
        return http_session().get(url, **kwargs)
    except requests.exceptions.ProxyError:
        _USE_DIRECT = True
        print("Configured proxy is unavailable; trying a direct public-model connection.", flush=True)
        return http_session(direct=True).get(url, **kwargs)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def fetch(url, target, quiet=False):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "zhengzi-pose-benchmark/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with public_get(url, stream=True, headers=headers, timeout=(20, 90)) as r:
                if r.status_code == 416 and offset:
                    total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
                    if total.isdigit() and int(total) == offset:
                        partial.replace(target)
                        return
                r.raise_for_status()
                append = offset > 0 and r.status_code == 206
                if not append:
                    offset = 0
                expected = int(r.headers.get("Content-Length", 0))
                received = 0
                with partial.open("ab" if append else "wb") as f, tqdm(
                    total=offset + expected if expected else None, initial=offset,
                    unit="B", unit_scale=True, desc=target.name, mininterval=2, disable=quiet
                ) as progress:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            received += len(chunk)
                            progress.update(len(chunk))
                if expected and received != expected:
                    raise IOError(f"Incomplete download: {received} / {expected}")
                partial.replace(target)
                return
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2)


def external_requirements(model_path):
    """Read tensor locations without loading multi-GiB parameter data into RAM."""
    import math
    import onnx
    model = onnx.load(str(model_path), load_external_data=False)
    required = {}
    root = Path(model_path).parent.resolve()
    for tensor in model.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        meta = {item.key: item.value for item in tensor.external_data}
        location = meta["location"]
        dest = (root / location).resolve()
        if Path(location).is_absolute() or not dest.is_relative_to(root):
            raise ValueError(f"Unsafe ONNX external tensor location: {location}")
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)
        size = int(meta.get("length", math.prod(tensor.dims) * dtype.itemsize))
        required[location] = max(required.get(location, 0), int(meta.get("offset", 0)) + size)
    return required


def ensure_external(spec, target, lock, lockfile, offline=False):
    if not spec.get("external_base_url"):
        return lock
    required = external_requirements(target)
    root = target.parent
    if not required:
        raise ValueError(f"Expected external tensors for {spec['id']}, found none")
    index_file = root / "remote_external_index.json"
    if index_file.exists():
        remote = json.loads(index_file.read_text(encoding="utf-8"))
    elif offline:
        remote = []
    else:
        response = public_get(spec["external_index_url"], timeout=(20, 60))
        response.raise_for_status()
        remote = response.json()
        if not isinstance(remote, list):
            raise ValueError("Unexpected external tensor index response")
        write_json(index_file, remote)
    remote = {Path(entry["path"]).name: entry for entry in remote if entry.get("type") == "file"}
    recorded = lock.get("external_files", {})

    def verify_one(location, size):
        dest = (root / location).resolve()
        entry = remote.get(Path(location).name, {})
        expected_size = entry.get("size", size)
        if expected_size < size:
            raise ValueError(f"Remote tensor too small: {location}")
        if not dest.exists() or dest.stat().st_size != expected_size:
            if offline:
                raise FileNotFoundError(f"Missing/incomplete external tensor: {dest}; run download without --offline")
            fetch(spec["external_base_url"] + quote(location, safe="/"), dest, quiet=True)
        if dest.stat().st_size != expected_size:
            raise IOError(f"External tensor size mismatch: {location}")
        digest = sha256(dest)
        official_hash = entry.get("lfs", {}).get("oid")
        previous_hash = recorded.get(location, {}).get("sha256")
        if official_hash and digest != official_hash:
            raise ValueError(f"Official LFS SHA-256 mismatch: {location}")
        if previous_hash and digest != previous_hash:
            raise ValueError(f"Local locked SHA-256 mismatch: {location}")
        return location, {"sha256": digest, "bytes": dest.stat().st_size,
                          "official_lfs_sha256": official_hash}

    verified = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(verify_one, location, size) for location, size in required.items()]
        for future in tqdm(as_completed(tasks), total=len(tasks), desc=spec["id"] + " tensors", mininterval=2):
            location, info = future.result()
            verified[location] = info
    # Stable digest covers every external file, not just the tiny ONNX graph.
    package = hashlib.sha256()
    package.update(lock["sha256"].encode("ascii"))
    for location, info in sorted(verified.items()):
        package.update(location.encode("utf-8"))
        package.update(info["sha256"].encode("ascii"))
    lock["external_files"] = verified
    lock["external_base_url"] = spec["external_base_url"]
    lock["graph_bytes"] = target.stat().st_size
    lock["bytes"] = target.stat().st_size + sum(item["bytes"] for item in verified.values())
    lock["package_sha256"] = package.hexdigest()
    write_json(lockfile, lock)
    return lock


def ensure_model(spec, root, offline=False):
    folder = Path(root) / spec["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target, lockfile = folder / "model.onnx", folder / "lock.json"
    if target.exists():
        digest = sha256(target)
        if lockfile.exists():
            lock = json.loads(lockfile.read_text(encoding="utf-8"))
            if digest != lock["sha256"]:
                raise RuntimeError(f"Weight hash changed: {target}")
            return target, ensure_external(spec, target, lock, lockfile, offline)
        lock = {"model": spec, "source_url": "local/unverified-origin", "sha256": digest,
                "bytes": target.stat().st_size}
        write_json(lockfile, lock)
        return target, ensure_external(spec, target, lock, lockfile, offline)
    if offline:
        raise FileNotFoundError(f"Missing weight: {target}. Run the download command first.")
    url = spec["url"]
    archive = folder / ("download.zip" if url.split("?")[0].endswith(".zip") else "download.onnx")
    if not archive.exists():
        try:
            fetch(url, archive)
        except requests.RequestException:
            if "download.openmmlab.com/mmpose/" not in url:
                raise
            # rtmlib documents this public mirror of the OpenMMLab checkpoints.
            url = "https://huggingface.co/Tau-J/RTMPose/resolve/main/" + url.rsplit("/", 1)[-1]
            fetch(url, archive)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            candidates = [n for n in z.namelist() if n.endswith(".onnx")]
            preferred = [n for n in candidates if Path(n).name == "end2end.onnx"]
            chosen = preferred or candidates
            if len(chosen) != 1:
                raise RuntimeError(f"Ambiguous ONNX files in {archive}: {candidates}")
            # Extract named data only; archive paths never become output paths.
            extracting = target.with_suffix(".extracting")
            with z.open(chosen[0]) as source, extracting.open("wb") as dest:
                while block := source.read(8 * 1024 * 1024):
                    dest.write(block)
            extracting.replace(target)
            for name in z.namelist():
                if Path(name).name in {"deploy.json", "pipeline.json", "detail.json"}:
                    (folder / Path(name).name).write_bytes(z.read(name))
    else:
        archive.replace(target)
    lock = {"model": spec, "source_url": url, "sha256": sha256(target),
            "bytes": target.stat().st_size, "downloaded_at_unix": time.time()}
    write_json(lockfile, lock)
    print(f"READY {spec['id']} {lock['bytes'] / 1024**2:.1f} MiB sha256={lock['sha256']}", flush=True)
    return target, ensure_external(spec, target, lock, lockfile, offline)
