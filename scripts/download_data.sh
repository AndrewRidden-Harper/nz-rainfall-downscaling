#!/usr/bin/env bash
# Download and unpack the New Zealand domain of CORDEX-ML-Bench (CC BY 4.0).
# Zenodo record 20985924 (28 June 2026), doi:10.5281/zenodo.15689546 (all versions).
# About 10.4 GB to download and 14.7 GB unpacked. Re-running resumes a partial download.
#
# Usage: bash scripts/download_data.sh
#        DATA_DIR=/some/other/folder bash scripts/download_data.sh

# Stop at the first error (-e), treat an unset variable as an error (-u), and
# make a pipeline fail if any command in it fails (pipefail).
set -euo pipefail

# Where the data goes: the DATA_DIR environment variable if it is set, otherwise
# a folder in the home directory. The data stays outside the repository.
DATA_DIR="${DATA_DIR:-$HOME/data/cordex-ml-bench}"

# The file to fetch. The record number in the address pins one exact version.
URL="https://zenodo.org/records/20985924/files/NZ_domain.zip?download=1"

# The checksum Zenodo publishes for that file, to detect a damaged download.
MD5="3fc16151630eb40a17e10cd34790130a"

# Create the folder if needed, and work inside it.
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# Download. -c continues a partial download; -O sets the name of the saved file.
wget -c -O NZ_domain.zip "$URL"

# Compare the file's checksum with the published one. A mismatch stops the script.
echo "$MD5  NZ_domain.zip" | md5sum -c -

# Unpack with Python's zipfile module, so the `unzip` program is not needed.
# -I runs Python in isolated mode, ignoring the current folder and the user's settings.
python3 -I -c "import zipfile; zipfile.ZipFile('NZ_domain.zip').extractall('.')"

echo "Data is in $DATA_DIR/NZ_domain"
