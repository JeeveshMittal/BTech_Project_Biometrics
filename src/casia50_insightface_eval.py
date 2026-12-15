"""Run the local 50-identity CASIA-FaceV5 check with InsightFace buffalo_l.

Input images remain in CASIA-FaceV5. Embeddings and pairwise scores remain in
memory and are not written to disk. Only aggregate metrics are saved.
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
import onnxruntime
import insightface
from insightface.app import FaceAnalysis


BASE = Path(__file__).resolve().parent.parent
DATASET = BASE / "CASIA-FaceV5"
OUTPUT = BASE / "outputs" / "evaluation_500_subject"
MODEL_ROOT = BASE / "outputs" / "casia50_smoke" / "insightface_models"
SEED = 20261209
SUBJECT_LIMIT = 500
CALIBRATION_COUNT = 250


def enroll_index(identity: str) -> int:
    token = f"{SEED}:{identity}:enroll".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % 5


def make_manifest():
    identities = sorted(path.name for path in DATASET.iterdir() if path.is_dir())[:SUBJECT_LIMIT]
    if len(identities) != SUBJECT_LIMIT:
        raise RuntimeError(f"Expected {SUBJECT_LIMIT} identities, found {len(identities)}")
    shuffled = identities.copy()
    random.Random(SEED).shuffle(shuffled)
    calibration = sorted(shuffled[:CALIBRATION_COUNT])
    quick_test = sorted(shuffled[CALIBRATION_COUNT:])
    split_for = {identity: "calibration" for identity in calibration}
    split_for.update({identity: "quick_test" for identity in quick_test})

    rows = []
    for identity in identities:
        files = sorted((DATASET / identity).glob("*.bmp"))
        if len(files) != 5:
            raise RuntimeError(f"Expected 5 BMPs for {identity}, found {len(files)}")
        enrollment = enroll_index(identity)
        for index, path in enumerate(files):
            if path.name != f"{identity}_{index}.bmp":
                raise RuntimeError(f"Unexpected image name: {path.name}")
            rows.append({
                "identity": identity,
                "split": split_for[identity],
                "role": "enrollment" if index == enrollment else "probe",
                "relative_path": path.relative_to(BASE).as_posix(),
            })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["identity", "split", "role", "relative_path"])
        writer.writeheader()
        writer.writerows(rows)
    return rows, calibration, quick_test


def extract(rows):
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(MODEL_ROOT),
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))

    embeddings = {}
    counts: Counter[str] = Counter()
    qualities = []
    latencies = []
    for row in rows:
        started = time.perf_counter()
        image_path = BASE / row["relative_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            counts["decode_error"] += 1
            latencies.append((time.perf_counter() - started) * 1000)
            continue
        faces = app.get(image)
        if len(faces) == 0:
            counts["no_face"] += 1
        elif len(faces) > 1:
            counts["multiple_faces"] += 1
        else:
            face = faces[0]
            vector = np.asarray(face.normed_embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm <= 1e-12:
                counts["invalid_embedding"] += 1
            else:
                embeddings[row["relative_path"]] = vector / norm
                bbox = np.asarray(face.bbox, dtype=float)
                box_area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
                qualities.append({
                    "det_score": float(face.det_score),
                    "face_box_fraction": float(box_area / (image.shape[0] * image.shape[1])),
                })
                counts["one_face_embedding"] += 1
        latencies.append((time.perf_counter() - started) * 1000)
    return embeddings, counts, qualities, latencies


def score_split(rows, identities, embeddings):
    enrollment, probes = {}, {}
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
    genuine, impostor = [], []
    for identity, vectors in probes.items():
        if identity not in enrollment:
            continue
        for probe in vectors:
            genuine.append(float(np.dot(probe, enrollment[identity])))
            for other, template in enrollment.items():
                if other != identity:
                    impostor.append(float(np.dot(probe, template)))
    return genuine, impostor, len(enrollment), sum(map(len, probes.values()))


def error_rates(genuine, impostor, threshold):
    far = float(np.mean(np.asarray(impostor) >= threshold)) if impostor else None
    frr = float(np.mean(np.asarray(genuine) < threshold)) if genuine else None
    return far, frr


def calibrate(genuine, impostor):
    if not genuine or not impostor:
        return None
    scores = np.unique(np.asarray(genuine + impostor, dtype=np.float64))
    candidates = np.concatenate(([-1.0], (scores[:-1] + scores[1:]) / 2, [1.0]))
    genuine_sorted = np.sort(np.asarray(genuine, dtype=np.float64))
    impostor_sorted = np.sort(np.asarray(impostor, dtype=np.float64))
    far = (
        len(impostor_sorted)
        - np.searchsorted(impostor_sorted, candidates, side="left")
    ) / len(impostor_sorted)
    frr = np.searchsorted(genuine_sorted, candidates, side="left") / len(genuine_sorted)
    best = np.lexsort((-candidates, (far + frr) / 2, np.abs(far - frr)))[0]
    return float(candidates[best])


def main():
    rows, calibration_ids, test_ids = make_manifest()
    embeddings, counts, qualities, latencies = extract(rows)
    cal_genuine, cal_impostor, cal_users, cal_probes = score_split(rows, set(calibration_ids), embeddings)
    test_genuine, test_impostor, test_users, test_probes = score_split(rows, set(test_ids), embeddings)
    threshold = calibrate(cal_genuine, cal_impostor)
    cal_far, cal_frr = error_rates(cal_genuine, cal_impostor, threshold) if threshold is not None else (None, None)
    test_far, test_frr = error_rates(test_genuine, test_impostor, threshold) if threshold is not None else (None, None)

    summary = {
    "run_type": "200-identity evaluation; exploratory only",
        "encoder_and_detector": "InsightFace buffalo_l (SCRFD detector; ResNet50@WebFace600K recognition model)",
        "model_root": str(MODEL_ROOT.relative_to(BASE)),
        "seed": SEED,
        "calibration_identity_count": len(calibration_ids),
        "quick_test_identity_count": len(test_ids),
        "images_in_manifest": len(rows),
        "processing_status_counts": dict(counts),
        "calibration": {
            "enrolled_identities": cal_users,
            "valid_probes": cal_probes,
            "genuine_comparisons": len(cal_genuine),
            "impostor_comparisons": len(cal_impostor),
            "calibrated_threshold": threshold,
            "FAR": cal_far,
            "FRR": cal_frr,
        },
        "quick_test": {
            "enrolled_identities": test_users,
            "valid_probes": test_probes,
            "genuine_comparisons": len(test_genuine),
            "impostor_comparisons": len(test_impostor),
            "FAR_at_calibration_threshold": test_far,
            "FRR_at_calibration_threshold": test_frr,
        },
        "latency_ms_per_image_including_decode_detection_and_embedding": {
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
        "mean_quality_diagnostics": {
            "detector_score": round(float(np.mean([q["det_score"] for q in qualities])), 4) if qualities else None,
            "face_box_fraction": round(float(np.mean([q["face_box_fraction"] for q in qualities])), 4) if qualities else None,
        },
        "versions": {
            "insightface": insightface.__version__,
            "onnxruntime": onnxruntime.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "limitations": [
            "Only 50 identities are included; treat all scores as exploratory.",
            "Still images from one session do not evaluate temporal continuous authentication.",
            "Embeddings are held in memory only; AES-GCM persistence and signed server decisions are not implemented in this step.",
        ],
        "calibration_identities": calibration_ids,
        "quick_test_identities": test_ids,
    }
    with (OUTPUT / "face_model_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
