#!/bin/sh
# Zero-DCE weights (Guo et al. 2020) from the authors' repository into data/weights
set -eu
cd "$(dirname "$0")/.."
URL="https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth"
SHA256="a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"
mkdir -p data/weights
curl -L --fail -o data/weights/zero_dce_epoch99.pth "$URL"
echo "$SHA256  data/weights/zero_dce_epoch99.pth" | shasum -a 256 -c -
