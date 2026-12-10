# CASIA-FaceV5 Evaluation Protocol

**Status:** 50-identity smoke-test protocol; results are exploratory and not final biometric performance claims.

## 1. Purpose and scope

This protocol evaluates the face-verification component of the proposed client-side continuous-authentication architecture. CASIA-FaceV5 contains still images captured in one session, so these experiments measure matching across images, not continuous authentication over time. Temporal behavior must be evaluated later with consented webcam sessions.

## 2. Dataset layout assumptions

- The dataset root is `CASIA-FaceV5/`.
- Each immediate subfolder represents one identity.
- Each identity folder contains five BMP images named with an identity and image index, such as `000_0.bmp` through `000_4.bmp`.
- The inventory found 500 identity folders and 2,500 BMP files. This protocol does not alter or rename those files.

If a later inventory finds a folder that does not have exactly five images, stop and report it before creating a manifest.

## 3. Identity split

The first run uses only the first 50 lexicographically sorted identity folders (`000` through `049`). Split identities, not individual images, so identities used to select the threshold do not occur in the final evaluation.

- **Smoke-test subset:** 50 identities (`000` through `049`).
- **Calibration set:** 10 identities, selected by shuffling the 50 sorted identity names with Python's `random.Random(20261209)`.
- **Quick test set:** the remaining 40 identities.
- **Reproducibility:** the exact lists are written to `outputs/casia50_smoke/manifest.csv` before pixel processing.
- No images from the final test identities may be used to select the decision threshold or tune score processing.

The 50-identity smoke-test results are for pipeline and protocol sanity only. They are too small to support strong generalization claims. After the pipeline is reviewed, a full 500-identity evaluation can use a new subject-wise split and threshold calibrated only on its larger calibration partition. The manifest includes relative file paths and split labels, not image content.

## 4. Enrollment and probe protocol

Run the same procedure independently within the calibration and test identity groups:

1. For each identity, select one of its five images for enrollment by computing SHA-256 over the UTF-8 string `20261209:<identity>:enroll`, interpreting the first eight digest bytes as an unsigned big-endian integer, and taking that integer modulo five. The resulting index selects the corresponding image suffix (`_0.bmp` through `_4.bmp`).
2. Use the other four images as probes for that identity.
3. Apply the same face detection, internal landmark alignment, encoder, and embedding normalization to enrollment and probe images. Do not choose or replace images after inspecting recognition scores.
4. Store enrollment templates only in the local evaluation environment. For the protected-template condition, encrypt the template with AES-GCM and keep the key separate from the ciphertext.
5. Compare each probe against its own identity template for genuine scores and against all other templates in the same split for impostor scores.

Expected comparisons, assuming all files pass preprocessing:

| Split | Identities | Genuine comparisons | Impostor comparisons |
|---|---:|---:|---:|
| Calibration | 10 | 40 | 360 |
| Quick test | 40 | 160 | 6,240 |

These pairwise scores are not statistically independent because each identity and image participates in multiple comparisons. Report the identity-level sample counts alongside pair counts.

## 5. Threshold selection and reporting

- Select one operating threshold using calibration scores only. The smoke-test implementation chooses the score threshold minimizing $|\mathrm{FAR}-\mathrm{FRR}|$, then minimizing their mean in case of a tie. Record the threshold-selection rule and value before evaluating the final test set.
- On the untouched test scores, report FAR, FRR, genuine acceptance rate, EER, and ROC/DET curves. Report operating-point FAR and FRR at the frozen calibration threshold separately from test-set EER.
- Where feasible, compute confidence intervals by resampling identities, rather than treating every pairwise score as an independent observation.
- Report preprocessing failures and enrollment failures by identity. Do not silently drop failures.
- Report encoder name/version, preprocessing configuration, similarity metric, score direction, threshold rule, random seed, and software versions.

## 6. Architecture-specific measurements

Compare plaintext local-template matching as the functional baseline with AES-GCM-protected local-template storage. Measure embedding and match latency, encryption/decryption latency, and encrypted-template size. Confirm that decryption with the correct key recovers the enrolled vector and that modified ciphertext fails authenticated decryption. These measurements evaluate local storage protection; they do not demonstrate matching over encrypted data or hide plaintext from a compromised client.

The session manager may be exercised with synthetic nonce-bound accept/step-up/lock decisions after the static verification pipeline is implemented. Such a simulation must be labeled separately from temporal biometric evaluation. Do not report continuous-authentication metrics such as false locks per hour or time-to-detect from this still-image dataset.

### 50-identity smoke-test run record

- Encoder/detector: InsightFace `buffalo_l` (ResNet50 recognition with SCRFD detection), ONNX Runtime CPU execution.
- Scope: 250 images from identities `000`--`049`; 10 calibration identities and 40 held-out quick-test identities. All 250 images produced exactly one face embedding.
- Calibration threshold: 0.432254 (cosine similarity).
- Calibration: 0/40 false rejects and 0/360 false accepts at the selected threshold.
- Quick test at the frozen threshold: 0/160 false rejects and 0/6,240 false accepts.
- Mean per-image decode, detection, alignment, and embedding latency: approximately 103 ms on CPU.
- These zero-error counts are exploratory, not evidence of deployment-level accuracy. The 50 identities are a small subset, the images come from one session, and pairwise comparisons are correlated. This run does not test AES-GCM template persistence, nonce-signature verification, video continuity, or spoof resistance.
- Use `outputs/casia50_smoke/face_model_summary.json` for the model-backed run. `outputs/casia50_smoke/summary.json` is the earlier ImageNet center-crop plumbing placeholder and must not be cited as biometric performance.

## 7. Data handling and limitations

Keep the source dataset unchanged and store generated manifests, summaries, and encrypted templates outside the source image folders. Do not upload images or embeddings to external services. Confirm the dataset's applicable usage terms from the acquisition source before distribution or publication. The public InsightFace pretrained weights are restricted to non-commercial research use; see `outputs/casia50_smoke/insightface_models/models/buffalo_l/MODEL_USAGE.txt`. CASIA-FaceV5's single-session still images cannot measure day-to-day variation, temporal smoothing behavior, liveness, presentation-attack resistance, or real continuous-session performance.
