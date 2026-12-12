#!/usr/bin/env bash
: <<'DOC'
Sends one photo to the running API and prints the JSON answer.

Usage: tools/predict.sh [image] [api url]
Defaults: a banana from the test set and http://localhost:8000
DOC

set -euo pipefail

IMAGE="${1:-data/GroceryStoreDataset/test/Fruit/Banana/Banana_001.jpg}"
URL="${2:-http://localhost:8000}"

curl --silent --show-error --form "file=@${IMAGE}" "${URL}/predict"
echo
