#!/usr/bin/env bash
# Download and unpack the New Zealand domain of CORDEX-ML-Bench (CC BY 4.0).
# Zenodo record 20985924 (28 June 2026), doi:10.5281/zenodo.15689546 (all versions).
# About 10.4 GB to download and 14.7 GB unpacked. Re-running resumes a partial download.
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/data/cordex-ml-bench}"
URL="https://zenodo.org/records/20985924/files/NZ_domain.zip?download=1"
MD5="3fc16151630eb40a17e10cd34790130a"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"
wget -c -O NZ_domain.zip "$URL"
echo "$MD5  NZ_domain.zip" | md5sum -c -
python3 -I -c "import zipfile; zipfile.ZipFile('NZ_domain.zip').extractall('.')"
echo "Data is in $DATA_DIR/NZ_domain"
