#!/bin/bash
# Paste this whole file into: Jenkins job -> Build Steps -> Execute shell
set -euo pipefail
cd "$WORKSPACE"
source settings.env
export KAGGLE_API_TOKEN            # bound from Jenkins Credentials

IMAGE="$DOCKERHUB_USER/fa23-bcs-137-food101"
KERNEL="$KAGGLE_USER/pdc-a2-fa23-bcs-137-train"
BATCH_DS="$KAGGLE_USER/fa23-bcs-137-batch"
CKPT_DS="$KAGGLE_USER/fa23-bcs-137-ckpt"
APP_URL="http://localhost:8000"
NAME_C=food101

echo "=== 1. Find the new batch ==="
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH" ]; then echo "No new batch in the latest commit - nothing to do."; exit 0; fi
BATCH_NAME=$(basename "$BATCH" .csv)
if [[ ! "$BATCH_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then echo "Bad batch file name"; exit 1; fi
BATCH_SHA=$(sha256sum "$BATCH" | cut -d' ' -f1)
echo "Batch: $BATCH ($(($(wc -l < "$BATCH") - 1)) rows approx.)"

rm -rf out && mkdir -p out/batch out/result
cp "$BATCH" out/batch/
printf '{"id":"%s","title":"fa23-bcs-137-batch","licenses":[{"name":"CC0-1.0"}]}\n' "$BATCH_DS" > out/batch/dataset-metadata.json
kaggle datasets version -p out/batch -m "$BATCH_NAME build $BUILD_NUMBER"

echo "Waiting for the dataset to be ready..."
sleep 30
for i in $(seq 1 40); do
  S=$(kaggle datasets status "$BATCH_DS" 2>&1 || true); echo "$S"
  echo "$S" | grep -qi ready && break
  [ "$i" = 40 ] && { echo "Dataset never became ready"; exit 1; }
  sleep 15
done

echo "=== 2. Start retraining on Kaggle (T4 x2) ==="
# fill in this build's batch and version (Jenkins restores the file on the next checkout)
sed -i -e "s/^BATCH_NAME = .*/BATCH_NAME = \"$BATCH_NAME\"/" \
       -e "s/^BATCH_SHA = .*/BATCH_SHA = \"$BATCH_SHA\"/" \
       -e "s/^MODEL_VERSION = .*/MODEL_VERSION = \"build-$BUILD_NUMBER\"/" kaggle/train.py
PUSH=$(kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 2>&1); echo "$PUSH"
if echo "$PUSH" | grep -qiE 'error|not valid'; then echo "Kernel push reported a problem"; exit 1; fi

echo "=== 3. Wait for Kaggle (40 min timeout) ==="
DEADLINE=$(($(date +%s) + 2400))
sleep 60
while true; do
  S=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$S"
  if echo "$S" | grep -qiE 'has status.*complete'; then break; fi
  if echo "$S" | grep -qiE 'has status.*(error|cancel)'; then echo "Kaggle run failed"; exit 1; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "Timed out"; exit 1; fi
  sleep 60
done

echo "=== 4. Download the results ==="
kaggle kernels output "$KERNEL" -p out/result
test -f out/result/model.pt && test -f out/result/metrics.json
cat out/result/metrics.json
# make sure this is the output of THIS build, not an older run
python3 -c "import json,sys; m=json.load(open('out/result/metrics.json')); sys.exit(m['model_version']!='build-$BUILD_NUMBER')"

echo "=== 5. Gate ==="
NEW=$(python3 -c "import json; print(json.load(open('out/result/metrics.json'))['accuracy'])")
OLD=$(curl -sf --max-time 30 "$APP_URL/accuracy" | python3 -c "import json,sys; print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "running model: $OLD | new model: $NEW"
if ! python3 -c "import sys; sys.exit(not float('$NEW') > float('$OLD'))"; then
  echo "model rejected"
  exit 0
fi

cp out/result/model.pt out/result/metrics.json app/
docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
echo "$DH_TOKEN" | docker login -u "$DH_USER" --password-stdin
docker push "$IMAGE:build-$BUILD_NUMBER"
docker push "$IMAGE:latest"
docker rm -f "$NAME_C" 2>/dev/null || true
docker run -d --name "$NAME_C" --restart always -p 8000:8000 "$IMAGE:latest"

for i in $(seq 1 30); do
  curl -sf "$APP_URL/accuracy" && break
  [ "$i" = 30 ] && { docker logs "$NAME_C"; exit 1; }
  sleep 5
done
echo

# the deployed model becomes the checkpoint for the next retrain
printf '{"id":"%s","title":"fa23-bcs-137-ckpt","licenses":[{"name":"CC0-1.0"}]}\n' "$CKPT_DS" > out/result/dataset-metadata.json
mkdir -p out/ckpt
cp out/result/model.pt out/result/dataset-metadata.json out/ckpt/
kaggle datasets version -p out/ckpt -m "build $BUILD_NUMBER acc $NEW"

echo "model deployed"
docker image prune -f >/dev/null || true
