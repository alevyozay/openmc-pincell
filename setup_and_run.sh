#!/usr/bin/env bash
# setup_and_run.sh - one-shot setup for the OpenMC pin-cell project (Ubuntu / WSL).
#
# Run it from the Ubuntu (WSL) terminal:
#     bash /mnt/c/Users/<your-windows-name>/Documents/openmc-pincell/setup_and_run.sh
#
# It is safe to run again: every step skips itself if it is already done.
# What it does:
#   1. Installs Miniforge (conda) in ~/miniforge3
#   2. Creates a conda environment called "openmc" with OpenMC + matplotlib
#   3. Downloads the ENDF/B-VIII.0 nuclear data (a few GB) to ~/nuclear-data
#   4. Copies the project into ~/openmc-pincell (faster than running from C:)
#   5. Runs the k-infinity sweep (graph + table)
#   6. Renders the two videos (neutron tracks + moderation)
#   and copies everything back next to this script.
#
# Add --quick for a fast, noisier test run:
#     bash .../setup_and_run.sh --quick

set -euo pipefail

QUICK=""
[ "${1:-}" = "--quick" ] && QUICK="--quick"

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_DIR="$HOME/miniforge3"
DATA_DIR="$HOME/nuclear-data"
WORK_DIR="$HOME/openmc-pincell"
DATA_URL="https://anl.box.com/shared/static/uhbxlrx7hvxqw27psymfbhi7bx7s6u6a.xz"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# 0. Basic tools
if ! command -v curl >/dev/null || ! command -v xz >/dev/null; then
    say "Installing curl and xz (asks for your Ubuntu password)"
    sudo apt-get update && sudo apt-get install -y curl xz-utils
fi

# 1. Miniforge
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    say "Installing Miniforge (conda)"
    curl -L -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
    "$CONDA_DIR/bin/conda" init bash >/dev/null
else
    say "Miniforge already installed"
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

# 2. OpenMC environment
if ! conda env list | grep -qE '^openmc\s'; then
    say "Creating the 'openmc' environment (takes a few minutes)"
    conda create -y -n openmc -c conda-forge openmc matplotlib ffmpeg
else
    say "'openmc' environment already exists"
fi
conda activate openmc
command -v ffmpeg >/dev/null || conda install -y -c conda-forge ffmpeg

# 3. Nuclear data
XS=$(find "$DATA_DIR" -name cross_sections.xml 2>/dev/null | head -1 || true)
if [ -z "$XS" ]; then
    say "Downloading ENDF/B-VIII.0 nuclear data (several GB, be patient)"
    mkdir -p "$DATA_DIR"
    curl -L -C - -o "$DATA_DIR/endfb-viii.0-hdf5.tar.xz" "$DATA_URL"
    say "Unpacking nuclear data"
    tar -xJf "$DATA_DIR/endfb-viii.0-hdf5.tar.xz" -C "$DATA_DIR"
    rm -f "$DATA_DIR/endfb-viii.0-hdf5.tar.xz"
    XS=$(find "$DATA_DIR" -name cross_sections.xml | head -1)
else
    say "Nuclear data already present"
fi
export OPENMC_CROSS_SECTIONS="$XS"
if ! grep -q OPENMC_CROSS_SECTIONS "$HOME/.bashrc"; then
    echo "export OPENMC_CROSS_SECTIONS=\"$XS\"" >> "$HOME/.bashrc"
fi
echo "OPENMC_CROSS_SECTIONS=$XS"

# 4. Project copy inside WSL
mkdir -p "$WORK_DIR"
cp "$SRC_DIR/pincell_sweep.py" "$SRC_DIR/pincell_movie.py" "$SRC_DIR/README.md" "$WORK_DIR/"
cd "$WORK_DIR"

# 5. k-infinity sweep -> graph + table
say "Running the k-infinity sweep ${QUICK:+(quick mode)}"
python pincell_sweep.py $QUICK
mkdir -p "$SRC_DIR/results"
cp results/results.csv results/k_inf_sweep.png "$SRC_DIR/results/"

# 6. Videos
say "Rendering the videos ${QUICK:+(quick mode)}"
python pincell_movie.py $QUICK
mkdir -p "$SRC_DIR/movies"
cp movies/*.mp4 movies/*.gif movies/*.png "$SRC_DIR/movies/" 2>/dev/null || true

say "Done. Open these in Windows:"
echo "  graph:  $SRC_DIR/results/k_inf_sweep.png"
echo "  videos: $SRC_DIR/movies/neutron_tracks.mp4 and moderation.mp4"
