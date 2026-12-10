"""Local 50-identity CASIA-FaceV5 pipeline smoke test.

This is plumbing validation only. The cached ResNet-18 weights are ImageNet
weights, not a face-recognition encoder, and this run uses a center crop because
no face detector model is available. Similarity metrics are not biometric
performance claims. No images or embeddings are uploaded or saved.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch
import torchvision
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms import Compose, Normalize, ToTensor


BASE = Path(__file__).resolve().parent
DATASET = BASE / "CASIA-FaceV5"
OUTPUT = BASE / "outputs" / "casia50_smoke"
SEED = 20261209
SUBJECT_LIMIT = 50
CALIBRATION_COUNT = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def enroll_index(identity: str) -> int:
    token = f"{SEED}:{identity}:enroll".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % 5


def make_manifest() -> tuple[list[dict[str, str]], list[str], list[str]]:
    if not DATASET.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET}")

    identities = sorted(path.name for path in DATASET.iterdir() if path.is_dir())
    if len(identities) < SUBJECT_LIMIT:
        raise RuntimeError(f"Expected at least {SUBJECT_LIMIT} identities; found {len(identities)}")
    identities = identities[:SUBJECT_LIMIT]

    shuffled = identities.copy()
    random.Random(SEED).shuffle(shuffled)
    calibration = sorted(shuffled[:CALIBRATION_COUNT])
    quick_test = sorted(shuffled[CALIBRATION_COUNT:])
    split_for = {identity: "calibration" for identity in calibration}
    split_for.update({identity: "quick_test" for identity in quick_test})

    rows: list[dict[str, str]] = []
    for identity in identities:
        folder = DATASET / identity
        files = sorted(folder.glob("*.bmp"))
        if len(files) != 5:
            raise RuntimeError(f"Expected exactly 5 BMPs for {identity}; found {len(files)}")
        chosen = enroll_index(identity)
        for image_index, image_path in enumerate(files):
            expected_name = f"{identity}_{image_index}.bmp"
            if image_path.name != expected_name:
                raise RuntimeError(
                    f"Unexpected filename for {identity}: expected {expected_name}, found {image_path.name}"
                )
            rows.append(
                {
                    "identity": identity,
                    "split": split_for[identity],
                    "role": "enrollment" if image_index == chosen else "probe",
                    "relative_path": image_path.relative_to(BASE).as_posix(),
                }
            )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["identity", "split", "role", "relative_path"])
        writer.writeheader()
        writer.writerows(rows)
    return rows, calibration, quick_test


def make_encoder() -> tuple[torch.nn.Module, Compose]:
    weights_file = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not weights_file.is_file():
        raise FileNotFoundError(
            "The locally cached ResNet-18 ImageNet weights are missing. "
            "This script will not download model files automatically."
        )
    model = resnet18(weights=None)
    state = torch.load(weights_file, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.eval().to(DEVICE)
    transform = Compose(
        [
            ToTensor(),
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return model, transform


def center_crop(image_path: Path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None, "decode_error", None
    height, width = image.shape[:2]
    side = min(height, width)
    left = max(0, (width - side) // 2)
    top = max(0, (height - side) // 2)
    crop = image[top : top + side, left : left + side]
    if crop.size == 0:
        return None, "empty_crop", None
    crop = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    quality = {
        "center_crop_fraction": round((side * side) / (height * width), 6),
        "crop_brightness_mean": round(float(np.mean(gray)), 3),
        "crop_laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
    }
    return crop, "center_crop_only", quality


def extract_embeddings(rows: list[dict[str, str]]):
    model, transform = make_encoder()

    embeddings: dict[str, np.ndarray] = {}
    quality_rows = []
    counts: Counter[str] = Counter()
    latencies = []
    batch_paths = rows
    batch_tensors = []
    batch_metadata = []

    @torch.inference_mode()
    def flush_batch():
        if not batch_tensors:
            return
        tensor = torch.stack(batch_tensors).to(DEVICE)
        vectors = model(tensor).detach().cpu().numpy().astype(np.float32)
        for metadata, vector in zip(batch_metadata, vectors):
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            embeddings[metadata["relative_path"]] = vector
        batch_tensors.clear()
        batch_metadata.clear()

    del batch_paths
    for row in rows:
        image_path = BASE / row["relative_path"]
        started = time.perf_counter()
        crop, status, quality = center_crop(image_path)
        if status == "center_crop_only":
            batch_tensors.append(transform(Image.fromarray(crop)))
            batch_metadata.append(row)
            counts[status] += 1
            quality_rows.append({"identity": row["identity"], **quality})
            if len(batch_tensors) == 16:
                flush_batch()
        else:
            counts[status] += 1
        latencies.append((time.perf_counter() - started) * 1000)
    flush_batch()
    return embeddings, counts, quality_rows, latencies


def score_split(rows, identities, embeddings):
    enrollment = {}
    probes = {}
    for row in rows:
        identity = row["identity"]
        if identity not in identities:
            continue
        vector = embeddings.get(row["relative_path"])
        if vector is None:
            continue
        if row["role"] == "enrollment":
            enrollment[identity] = vector
        else:
            probes.setdefault(identity, []).append(vector)

    genuine = []
    impostor = []
    for identity, probe_vectors in probes.items():
        if identity not in enrollment:
            continue
        for probe in probe_vectors:
            genuine.append(float(np.dot(probe, enrollment[identity])))
            for other_identity, template in enrollment.items():
                if other_identity != identity:
                    impostor.append(float(np.dot(probe, template)))
    return genuine, impostor, len(enrollment), sum(map(len, probes.values()))


def error_rates(genuine, impostor, threshold):
    far = float(np.mean(np.asarray(impostor) >= threshold)) if impostor else None
    frr = float(np.mean(np.asarray(genuine) < threshold)) if genuine else None
    return far, frr


def calibration_threshold(genuine, impostor):
    if not genuine or not impostor:
        return None
    all_scores = np.unique(np.asarray(genuine + impostor, dtype=np.float64))
    candidates = np.concatenate(([-1.0], (all_scores[:-1] + all_scores[1:]) / 2, [1.0]))
    scored = []
    for threshold in candidates:
        far, frr = error_rates(genuine, impostor, float(threshold))
        scored.append((abs(far - frr), (far + frr) / 2, -float(threshold), float(threshold)))
    return min(scored)[-1]


def main():
    rows, calibration_ids, test_ids = make_manifest()
    embeddings, detection_counts, quality_rows, latencies = extract_embeddings(rows)

    cal_genuine, cal_impostor, cal_enrolled, cal_probes = score_split(rows, set(calibration_ids), embeddings)
    test_genuine, test_impostor, test_enrolled, test_probes = score_split(rows, set(test_ids), embeddings)
    threshold = calibration_threshold(cal_genuine, cal_impostor)
    cal_far, cal_frr = error_rates(cal_genuine, cal_impostor, threshold) if threshold is not None else (None, None)
    test_far, test_frr = error_rates(test_genuine, test_impostor, threshold) if threshold is not None else (None, None)

    summary = {
        "run_type": "50-subject smoke test; exploratory only",
        "encoder": "Torchvision ResNet-18 ImageNet weights; generic visual features, not a face-recognition model",
        "face_detector": "Unavailable; deterministic center crop used for pipeline smoke test",
        "seed": SEED,
        "calibration_identity_count": len(calibration_ids),
        "quick_test_identity_count": len(test_ids),
        "images_in_manifest": len(rows),
        "image_processing_status_counts": dict(detection_counts),
        "calibration": {
            "enrolled_identities": cal_enrolled,
            "valid_probes": cal_probes,
            "genuine_comparisons": len(cal_genuine),
            "impostor_comparisons": len(cal_impostor),
            "calibrated_threshold": threshold,
            "FAR_at_calibrated_threshold": cal_far,
            "FRR_at_calibrated_threshold": cal_frr,
        },
        "quick_test": {
            "enrolled_identities": test_enrolled,
            "valid_probes": test_probes,
            "genuine_comparisons": len(test_genuine),
            "impostor_comparisons": len(test_impostor),
            "FAR_at_frozen_calibration_threshold": test_far,
            "FRR_at_frozen_calibration_threshold": test_frr,
        },
        "latency_ms_per_image_including_decode_and_crop": {
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
        "mean_face_quality_diagnostics": {
            key: round(float(np.mean([row[key] for row in quality_rows])), 3) if quality_rows else None
            for key in ("center_crop_fraction", "crop_brightness_mean", "crop_laplacian_variance")
        },
        "environment": {
            "python": __import__("sys").version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "device": str(DEVICE),
        },
        "limitations": [
            "ImageNet ResNet-18 features are not a face-recognition embedding; similarity metrics only smoke-test plumbing.",
            "No face detection or alignment was performed; center crop assumes CASIA's controlled image framing.",
            "CASIA-FaceV5 contains still images from one session; no temporal continuous-authentication claims are possible.",
            "This step does not persist embeddings and does not yet implement AES-GCM template storage or signed server decisions.",
        ],
        "calibration_identities": calibration_ids,
        "quick_test_identities": test_ids,
    }
    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
