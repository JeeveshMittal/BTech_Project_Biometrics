# Privacy-Preserving Continuous Biometric Authentication

Research prototype and evaluation documentation for face verification using deep embeddings, protected local templates, and signed session decisions.

## Project layout
- `docs/`: architecture and evaluation protocol documents
- `src/`: evaluation and crypto prototype scripts
- `final_execution_guide.ipynb`: executable 500-identity evaluation
- `outputs/`: local evaluation outputs (ignored by Git)
- `CASIA-FaceV5/`: local dataset (ignored by Git; obtain/use under its license)

## Run
Create/activate a Python environment with the dependencies listed in `requirements.txt`, place CASIA-FaceV5 at the project root, and run the notebook from the project root. The notebook writes aggregate results under `outputs/evaluation_500_subject/`.

The public InsightFace buffalo_l pretrained weights are limited to non-commercial research use. Check dataset terms before sharing results or redistributing data. Static CASIA still-image results do not establish video continuity, liveness, or spoof resistance. Crypto prototype persistent key custody is not yet validated.
