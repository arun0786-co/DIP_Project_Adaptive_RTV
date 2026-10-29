#!/bin/sh
# download the LOL dataset (Wei et al. 2018) into data/lol_dataset and check its hash
set -eu
cd "$(dirname "$0")/.."
URL="https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip"
SHA256="419fddc48958cd0f5599939ee0248852a37ceb8bb738c9b9525e95b25a89de9a"
mkdir -p data/lol_download
curl -L --fail -o data/lol_download/lol_dataset.zip "$URL"
echo "$SHA256  data/lol_download/lol_dataset.zip" | shasum -a 256 -c -
unzip -q -o data/lol_download/lol_dataset.zip -d data
find data/lol_dataset -name .DS_Store -delete
rm -r data/lol_download
echo "LOL ready: $(ls data/lol_dataset/our485/low | wc -l) training and $(ls data/lol_dataset/eval15/low | wc -l) test pairs"
