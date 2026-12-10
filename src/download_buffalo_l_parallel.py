"""Download the approved buffalo_l archive with verified HTTP byte ranges."""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

import requests


BASE = Path(__file__).resolve().parent
MODEL_ROOT = BASE / "outputs" / "casia50_smoke" / "insightface_models"
ARCHIVE = MODEL_ROOT / "models" / "buffalo_l.zip"
CHUNKS = MODEL_ROOT / "_buffalo_l_chunks"
URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"
CHUNK_SIZE = 1024 * 1024
WORKERS = 16
LOCK = threading.Lock()
COMPLETE = 0


def get_total_size() -> int:
    response = requests.get(URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=(20, 60))
    try:
        if response.status_code != 206:
            raise RuntimeError(f"Range probe expected HTTP 206, received {response.status_code}")
        match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
        if not match:
            raise RuntimeError(f"Unexpected Content-Range: {response.headers.get('Content-Range')}")
        return int(match.group(1))
    finally:
        response.close()


def fetch_chunk(index: int, start: int, end: int, total: int) -> Path:
    global COMPLETE
    path = CHUNKS / f"part_{index:03d}.bin"
    expected = end - start + 1
    if path.is_file() and path.stat().st_size == expected:
        return path

    for attempt in range(1, 6):
        try:
            with requests.get(
                URL,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(30, 180),
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"Part {index}: expected HTTP 206, got {response.status_code}")
                expected_range = f"bytes {start}-{end}/{total}"
                if response.headers.get("Content-Range") != expected_range:
                    raise RuntimeError(
                        f"Part {index}: expected Content-Range {expected_range}, "
                        f"got {response.headers.get('Content-Range')}"
                    )
                temp_path = path.with_suffix(".tmp")
                received = 0
                with temp_path.open("wb") as stream:
                    for data in response.iter_content(chunk_size=1024 * 1024):
                        if data:
                            stream.write(data)
                            received += len(data)
                if received != expected:
                    temp_path.unlink(missing_ok=True)
                    raise RuntimeError(f"Part {index}: expected {expected} bytes, received {received}")
                temp_path.replace(path)
            with LOCK:
                COMPLETE += expected
                print(f"Downloaded {COMPLETE:,}/{total:,} bytes", flush=True)
            return path
        except Exception:
            path.with_suffix(".tmp").unlink(missing_ok=True)
            if attempt == 5:
                raise
            time.sleep(min(attempt * 2, 10))

    raise RuntimeError(f"Part {index} failed")


def main() -> None:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    total = get_total_size()
    ranges = []
    for index, start in enumerate(range(0, total, CHUNK_SIZE)):
        end = min(start + CHUNK_SIZE, total) - 1
        ranges.append((index, start, end, total))

    print(f"Archive size: {total:,} bytes; chunks: {len(ranges)}; parallel workers: {WORKERS}", flush=True)
    results: dict[int, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(fetch_chunk, *args): args[0] for args in ranges}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()

    temp_archive = ARCHIVE.with_suffix(".zip.tmp")
    with temp_archive.open("wb") as output:
        for index in range(len(ranges)):
            with results[index].open("rb") as part:
                shutil.copyfileobj(part, output, length=8 * 1024 * 1024)
    if temp_archive.stat().st_size != total:
        raise RuntimeError(f"Assembled archive size mismatch: {temp_archive.stat().st_size} != {total}")
    with zipfile.ZipFile(temp_archive) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP validation failed at member: {bad_member}")
        names = set(archive.namelist())
        required = {"det_10g.onnx", "w600k_r50.onnx"}
        if not required.issubset(names):
            raise RuntimeError(f"Archive is missing required model files: {sorted(required - names)}")
    os.replace(temp_archive, ARCHIVE)
    model_dir = ARCHIVE.parent / "buffalo_l"
    model_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        archive.extractall(model_dir)
    usage_note = model_dir / "MODEL_USAGE.txt"
    usage_note.write_text(
        "Model package: InsightFace buffalo_l\n"
        "Source: https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip\n"
        "Model terms: InsightFace public pretrained models are restricted to non-commercial research use.\n"
        "Checked against the official model-zoo documentation on 2026-12-10.\n",
        encoding="utf-8",
    )
    print(f"Verified and extracted model to {model_dir.relative_to(BASE)}", flush=True)


if __name__ == "__main__":
    main()
