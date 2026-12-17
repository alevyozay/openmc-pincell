#!/usr/bin/env bash
# make_movies.sh - render the two OpenMC videos (run from the Ubuntu / WSL window):
#     bash /mnt/c/Users/<you>/Documents/openmc-pincell/make_movies.sh          # full quality
#     bash /mnt/c/Users/<you>/Documents/openmc-pincell/make_movies.sh --quick  # fast test
# Needs setup_and_run.sh to have been run once before.
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate openmc
command -v ffmpeg >/dev/null || conda install -y -c conda-forge ffmpeg
if [ -z "${OPENMC_CROSS_SECTIONS:-}" ]; then
    OPENMC_CROSS_SECTIONS=$(find "$HOME/nuclear-data" -name cross_sections.xml | head -1)
    export OPENMC_CROSS_SECTIONS
fi
mkdir -p "$HOME/openmc-pincell"
cp "$SRC_DIR"/pincell_sweep.py "$SRC_DIR"/pincell_movie.py "$HOME/openmc-pincell/"
cd "$HOME/openmc-pincell"
python pincell_movie.py "$@"
mkdir -p "$SRC_DIR/movies"
cp movies/*.mp4 movies/*.gif movies/*.png "$SRC_DIR/movies/" 2>/dev/null || true
echo
echo "==> Videos copied to $SRC_DIR/movies - open them in Windows."
