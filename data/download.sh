#!/usr/bin/env bash
# Downloads DICES (Aroyo et al., 2023), CC-BY-4.0, into data/raw/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw
if [ ! -d raw/dices-dataset ]; then
  git clone --depth 1 https://github.com/google-research-datasets/dices-dataset raw/dices-dataset
fi
ls raw/dices-dataset/350 raw/dices-dataset/990
