#!/bin/bash
# Run on the VM after the first Kaggle run is COMPLETE (and after "docker login").
set -euo pipefail
cd "$(dirname "$0")/.."
source settings.env
IMAGE="$DOCKERHUB_USER/fa23-bcs-137-food101"

mkdir -p backup
kaggle kernels output "$KAGGLE_USER/pdc-a2-fa23-bcs-137-train" -p backup
cat backup/metrics.json

# 1) the model becomes the checkpoint for later retrains
D=$(mktemp -d)
cp backup/model.pt "$D/"
printf '{"id":"%s/fa23-bcs-137-ckpt","title":"fa23-bcs-137-ckpt","licenses":[{"name":"CC0-1.0"}]}\n' \
  "$KAGGLE_USER" > "$D/dataset-metadata.json"
kaggle datasets version -p "$D" -m "first model"

# 2) build, push, run
cp backup/model.pt backup/metrics.json app/
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
docker push "$IMAGE:build-0"
docker push "$IMAGE:latest"
docker rm -f food101 2>/dev/null || true
docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
sleep 20
curl -s http://localhost:8000/accuracy; echo
