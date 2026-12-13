#!/bin/bash
# After your own pipeline tests: put the ORIGINAL first model back before grading.
set -euo pipefail
cd "$(dirname "$0")/.."
source settings.env
IMAGE="$DOCKERHUB_USER/fa23-bcs-137-food101"

D=$(mktemp -d)
cp backup/model.pt "$D/"
printf '{"id":"%s/fa23-bcs-137-ckpt","title":"fa23-bcs-137-ckpt","licenses":[{"name":"CC0-1.0"}]}\n' \
  "$KAGGLE_USER" > "$D/dataset-metadata.json"
kaggle datasets version -p "$D" -m "reset to first model"

docker pull "$IMAGE:build-0"
docker tag "$IMAGE:build-0" "$IMAGE:latest"
docker push "$IMAGE:latest"
docker rm -f food101 2>/dev/null || true
docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
sleep 20
curl -s http://localhost:8000/accuracy; echo
