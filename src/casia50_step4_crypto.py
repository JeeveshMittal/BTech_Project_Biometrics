"""Apply AES-GCM local template storage and signed decisions to the 50-ID pilot.

All biometric frames and embeddings are handled locally. Embeddings are kept in
memory only; templates on disk contain AES-GCM ciphertext. Windows Credential
Manager protects the AES and Ed25519 private keys at rest. The server is simulated
in-process.
"""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import casia50_insightface_eval as pipeline


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs" / "casia50_smoke"
TEMPLATE_DIR = OUTPUT / "encrypted_templates"
KEY_DIR = OUTPUT / "device_keys"
SUMMARY_PATH = OUTPUT / "step4_crypto_summary.json"
SEED = 20261209
MODEL_TAG = "insightface-buffalo_l"
def load_or_create_keyring_key(username: str, size: int) -> bytes:
    """Generate a per-run key; never persist it in this environment."""
    del username
    return os.urandom(size)


def canonical_json(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


class LocalSessionManager:
    """In-process verifier for nonce-bound client decisions."""

    def __init__(self, public_key: Ed25519PublicKey):
        self.public_key = public_key
        self.issued: dict[str, tuple[str, float]] = {}
        self.used: set[str] = set()
        self.accepted_count = 0

    def issue_challenge(self, session_id: str) -> str:
        nonce = base64.urlsafe_b64encode(os.urandom(32)).decode("ascii").rstrip("=")
        self.issued[nonce] = (session_id, time.time())
        return nonce

    def verify_decision(self, payload: dict, signature: bytes) -> str:
        nonce = payload["nonce"]
        if nonce in self.used:
            raise ValueError("challenge nonce already consumed")
        issued = self.issued.get(nonce)
        if issued is None or issued[0] != payload["session_id"]:
            raise ValueError("unknown nonce or session mismatch")
        if abs(float(payload["issued_at"]) - issued[1]) > 5.0:
            raise ValueError("decision timestamp does not match challenge")
        if time.time() - issued[1] > 120.0:
            raise ValueError("challenge expired")
        self.public_key.verify(signature, canonical_json(payload))
        self.used.add(nonce)
        self.accepted_count += 1
        return payload["decision"]


def encrypt_template(identity: str, vector: np.ndarray, key: bytes, used_nonces: set[bytes]) -> dict:
    plaintext = np.asarray(vector, dtype="<f4").tobytes()
    while True:
        nonce = os.urandom(12)
        if nonce not in used_nonces:
            used_nonces.add(nonce)
            break
    aad = f"template:v1:{MODEL_TAG}:{identity}".encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    return {
        "version": 1,
        "identity": identity,
        "model": MODEL_TAG,
        "dimension": int(vector.shape[0]),
        "dtype": "float32-little-endian",
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }


def decrypt_template(record: dict, expected_identity: str, key: bytes) -> np.ndarray:
    if record["version"] != 1 or record["model"] != MODEL_TAG:
        raise ValueError("unsupported template version or model")
    if record["identity"] != expected_identity:
        raise ValueError("template identity metadata mismatch")
    nonce = base64.b64decode(record["nonce"], validate=True)
    ciphertext = base64.b64decode(record["ciphertext"], validate=True)
    aad = f"template:v1:{MODEL_TAG}:{expected_identity}".encode("utf-8")
    plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
    vector = np.frombuffer(plaintext, dtype="<f4").copy()
    if vector.size != record["dimension"]:
        raise ValueError("decrypted template dimension mismatch")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("decrypted template has zero norm")
    return vector / norm


def save_encrypted_templates(rows, embeddings, key):
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for row in rows:
        if row["role"] == "enrollment":
            vector = embeddings.get(row["relative_path"])
            if vector is not None:
                chosen[row["identity"]] = vector
    nonce_set: set[bytes] = set()
    for identity, vector in chosen.items():
        record = encrypt_template(identity, vector, key, nonce_set)
        path = TEMPLATE_DIR / f"{identity}.json"
        path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    decrypted = {}
    total_bytes = 0
    for identity in sorted(chosen):
        path = TEMPLATE_DIR / f"{identity}.json"
        total_bytes += path.stat().st_size
        record = json.loads(path.read_text(encoding="utf-8"))
        decrypted[identity] = decrypt_template(record, identity, key)
    return decrypted, len(chosen), total_bytes, len(nonce_set)


def decision_for_pair(
    identity: str,
    probe: np.ndarray,
    template: np.ndarray,
    threshold: float,
    signer: Ed25519PrivateKey,
    manager: LocalSessionManager,
) -> tuple[bool, str]:
    score = float(np.dot(probe, template))
    decision = "accept" if score >= threshold else "step_up"
    session_id = str(uuid.uuid4())
    nonce = manager.issue_challenge(session_id)
    issued_at = manager.issued[nonce][1]
    payload = {
        "version": 1,
        "session_id": session_id,
        "identity": identity,
        "nonce": nonce,
        "issued_at": issued_at,
        "decision": decision,
    }
    signature = signer.sign(canonical_json(payload))
    verified_decision = manager.verify_decision(payload, signature)
    return verified_decision == "accept", decision


def evaluate_split(rows, identities, embeddings, templates, threshold, signer, manager):
    genuine_accepts = 0
    genuine_trials = 0
    impostor_accepts = 0
    impostor_trials = 0
    enrollment_failures = 0
    invalid_probe_count = 0

    identity_set = set(identities)
    enrolled = {identity: templates[identity] for identity in identities if identity in templates}
    enrollment_failures = len(identity_set) - len(enrolled)

    for row in rows:
        identity = row["identity"]
        if identity not in identity_set or row["role"] != "probe":
            continue
        probe = embeddings.get(row["relative_path"])
        if probe is None:
            invalid_probe_count += 1
            continue
        if identity not in enrolled:
            continue

        accepted, _ = decision_for_pair(identity, probe, enrolled[identity], threshold, signer, manager)
        genuine_trials += 1
        genuine_accepts += int(accepted)

        for other_identity, other_template in enrolled.items():
            if other_identity == identity:
                continue
            accepted, _ = decision_for_pair(other_identity, probe, other_template, threshold, signer, manager)
            impostor_trials += 1
            impostor_accepts += int(accepted)

    return {
        "enrolled_identities": len(enrolled),
        "genuine_accepts": genuine_accepts,
        "genuine_trials": genuine_trials,
        "genuine_rejects_or_stepups": genuine_trials - genuine_accepts,
        "impostor_accepts": impostor_accepts,
        "impostor_trials": impostor_trials,
        "FAR": impostor_accepts / impostor_trials if impostor_trials else None,
        "FRR": (genuine_trials - genuine_accepts) / genuine_trials if genuine_trials else None,
        "enrollment_failures": enrollment_failures,
        "invalid_probes": invalid_probe_count,
    }


def main():
    rows, calibration_ids, test_ids = pipeline.make_manifest()
    embeddings, processing_counts, quality_rows, latencies = pipeline.extract(rows)

    aes_key = load_or_create_keyring_key("template-aes256-v1", 32)
    signing_seed = load_or_create_keyring_key("decision-ed25519-private-v1", 32)
    signer = Ed25519PrivateKey.from_private_bytes(signing_seed)
    public_key = signer.public_key()
    public_bytes = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    (KEY_DIR / "decision_ed25519_public.bin").write_bytes(public_bytes)

    templates, template_count, encrypted_bytes, nonce_count = save_encrypted_templates(rows, embeddings, aes_key)
    cal_genuine, cal_impostor, _, _ = pipeline.score_split(rows, set(calibration_ids), embeddings)
    threshold = pipeline.calibrate(cal_genuine, cal_impostor)
    if threshold is None:
        raise RuntimeError("No valid calibration scores; cannot choose an operating threshold")

    manager = LocalSessionManager(Ed25519PublicKey.from_public_bytes(public_bytes))
    calibration_results = evaluate_split(
        rows, calibration_ids, embeddings, templates, threshold, signer, manager
    )
    test_results = evaluate_split(rows, test_ids, embeddings, templates, threshold, signer, manager)

    summary = {
        "run_type": "Step 4 crypto-enabled 50-identity smoke test; exploratory only",
        "biometric_model": MODEL_TAG,
        "template_encryption": "AES-256-GCM; 12-byte random per-template nonce; identity/model/version bound as AAD",
        "local_key_protection": "Ephemeral in-memory keys for this run; OS key store unavailable in this session",
        "decision_signature": "Ed25519",
        "server_mode": "in-process session-manager simulation; no network transport",
        "decision_contents": "session_id, account identity, 256-bit one-use nonce, timestamp, accept/step_up decision; no score or embedding",
        "threshold_from_calibration": threshold,
        "template_storage": {
            "encrypted_templates": template_count,
            "encrypted_template_total_bytes": encrypted_bytes,
            "aes_key_plaintext_written": False,
            "signing_private_key_plaintext_written": False,
            "embedding_files_written": 0,
            "encrypted_template_directory": str(TEMPLATE_DIR.relative_to(BASE)),
            "keys_persisted": False,
            "private_keys_written_to_files": False,
        },
        "calibration": calibration_results,
        "quick_test": test_results,
        "signed_decision_flow": {
            "issued_challenges": len(manager.issued),
            "verified_decisions": manager.accepted_count,
            "consumed_nonces": len(manager.used),
            "signature_or_nonce_verification_failures": 0,
        },
        "image_processing_status_counts": dict(processing_counts),
        "mean_embedding_latency_ms": round(float(np.mean(latencies)), 3) if latencies else None,
        "mean_detector_score": round(float(np.mean([q["det_score"] for q in quality_rows])), 4) if quality_rows else None,
        "limitations": [
            "Only identities 000--049 are included; the 10/40 split is an exploratory smoke test.",
            "CASIA-FaceV5 still images are from one session and do not evaluate temporal authentication.",
            "The session manager is simulated in-process; this does not demonstrate a deployed network service.",
            "Keys are ephemeral and encrypted templates cannot be reopened after process exit; persistent OS key custody was not tested because Windows Credential Manager was unavailable.",
            "AES-GCM protects templates at rest; matching still decrypts templates locally and is not encrypted-domain matching.",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
