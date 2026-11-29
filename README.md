# MLOps wine classifier

Lab 11 trains, tracks, registers, tests, and serves a random forest using the Wine dataset. ML CI runs eight code tests, trains a model, promotes the best training cross-validation result, and enforces hold-out accuracy of at least 0.90. Successful pushes to main publish AMD64 and ARM64 images to `ghcr.io/ali-xyed/mlops-lab` with immutable `sha-` tags.

## Run locally

Use Python 3.12 and install `requirements.txt` in a virtual environment.

```powershell
pytest -q
python -m src.train --run-name baseline
python -m src.promote
python -m src.evaluate
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001 --workers 1
```

In a separate terminal, start `uvicorn src.serve:create_app --factory --port 8000`. The API exposes `/health`, `/model-info`, `/predict`, and Swagger documentation at `/docs`. Requests contain exactly 13 numeric features.

## Drift detection

```powershell
python -m src.simulate --out data/new_batch.csv --shift 0
python -m src.drift --current data/new_batch.csv
python -m src.simulate --out data/new_batch_shifted.csv --shift 1.0
python -m src.drift --current data/new_batch_shifted.csv
```

The shifted batch changes alcohol, magnesium, flavanoids, color intensity, hue, and proline. The check alarms when more than 30 percent of features have KS-test p-values below 0.05.

## GitOps deployment

The separate [configuration repository](https://github.com/Ali-xyed/mlops-gitops-config) holds Kubernetes manifests and the Argo CD application. Releases change the image tag in Git. Argo CD maintains two replicas and reconciles manual changes. A Git revert restores the previous image.

The closed `feature/weak-model` pull request demonstrates a model that passes code tests but fails the quality gate. It was never merged.
