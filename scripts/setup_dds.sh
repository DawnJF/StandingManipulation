#!/usr/bin/env bash
# Install the native library before building the Python DDS binding.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ! conda run -n g1wbc python -V >/dev/null 2>&1; then
  conda env create -f environment.yml
fi
PREFIX="$(conda run -n g1wbc python -c 'import sys; print(sys.prefix)')"
SOURCE_DIR="$PREFIX/src"
CYCLONE_VERSION=0.10.5
SDK_COMMIT=814556d15970dd2ecf1c9984e845ca02ab07e206
mkdir -p "$SOURCE_DIR"
if [[ ! -f "$PREFIX/.cyclonedds-$CYCLONE_VERSION-installed" ]]; then
  CYCLONE_SOURCE="${G1WBC_CYCLONE_SOURCE:-$SOURCE_DIR/cyclonedds}"
  if [[ ! -d "$CYCLONE_SOURCE" ]]; then
    git clone --depth 1 --branch "$CYCLONE_VERSION" https://github.com/eclipse-cyclonedds/cyclonedds.git "$CYCLONE_SOURCE"
  fi
  cmake -S "$CYCLONE_SOURCE" -B "$SOURCE_DIR/cyclonedds-build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DENABLE_SECURITY=OFF -DENABLE_SHM=OFF
  cmake --build "$SOURCE_DIR/cyclonedds-build" --target install --parallel 4
  touch "$PREFIX/.cyclonedds-$CYCLONE_VERSION-installed"
fi
SDK="$SOURCE_DIR/unitree-sdk2-python"
if [[ ! -d "$SDK/.git" ]]; then
  git clone --no-checkout https://github.com/unitreerobotics/unitree_sdk2_python.git "$SDK"
fi
git -C "$SDK" checkout --detach "$SDK_COMMIT"
# The SDK loads a CRC library from its source tree. The editable install retains it.
export CYCLONEDDS_HOME="$PREFIX"
conda run --no-capture-output -n g1wbc python -m pip install \
  -r requirements.txt 'cyclonedds==0.10.2' 'osqp==1.0.4' 'pytest==8.4.2' \
  -e "$SDK" -e .
conda env config vars set -n g1wbc "CYCLONEDDS_HOME=$PREFIX"
conda run -n g1wbc python -m pip list --format=freeze > "$PREFIX/g1wbc-pip-versions.txt"
