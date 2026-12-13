# pdc-a2-fa23-bcs-137

CSC334 Assignment 2: Food-101 classifier (ResNet-50), trained on Kaggle T4 x2, served with
FastAPI in Docker, retrained and redeployed by Jenkins on every new data batch.

    push data/batch_XX.csv -> GitHub webhook -> Jenkins -> Kaggle dataset + T4 x2 retrain
      -> accuracy gate -> Docker Hub (latest, build-N) -> container on the VM

| Path | Content |
|---|---|
| config/, split.py, data/ | personal split |
| kaggle/ | train.py, kernel-metadata.json |
| app/, Dockerfile | GET /accuracy, POST /predict on port 8000 |
| jenkins/build.sh | Execute-shell step of the Freestyle job |
| scripts/ | VM setup, first run, first deploy, reset, test batch |
