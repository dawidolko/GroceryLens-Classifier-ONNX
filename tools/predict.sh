#!/usr/bin/env bash
: <<'DOC'
Wysyła jedno zdjęcie do działającego API i wypisuje odpowiedź JSON.

Użycie: tools/predict.sh [zdjęcie] [adres api]
Domyślnie: banan ze zbioru testowego i http://localhost:8000
DOC

set -euo pipefail

IMAGE="${1:-data/GroceryStoreDataset/test/Fruit/Banana/Banana_001.jpg}"
URL="${2:-http://localhost:8000}"

curl --silent --show-error --form "file=@${IMAGE}" "${URL}/predict"
echo
