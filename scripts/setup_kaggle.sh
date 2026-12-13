#!/bin/bash
# Run once on the VM, after editing settings.env and exporting KAGGLE_API_TOKEN.
# Creates the two private datasets and starts the FIRST training run.
set -euo pipefail
cd "$(dirname "$0")/.."
source settings.env
sed -i "s/KAGGLE_USERNAME/$KAGGLE_USER/g" kaggle/kernel-metadata.json

for KIND in batch ckpt; do
  D=$(mktemp -d)
  echo "placeholder" > "$D/placeholder.txt"
  printf '{"id":"%s/fa23-bcs-137-%s","title":"fa23-bcs-137-%s","licenses":[{"name":"CC0-1.0"}]}\n' \
    "$KAGGLE_USER" "$KIND" "$KIND" > "$D/dataset-metadata.json"
  kaggle datasets create -p "$D"
done
sleep 90
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
echo "Check progress with: kaggle kernels status $KAGGLE_USER/pdc-a2-fa23-bcs-137-train"
