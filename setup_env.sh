#!/usr/bin/env bash

# Ensure CONDA_PREFIX is set
if [ -z "$CONDA_PREFIX" ]; then
  echo "Error: CONDA_PREFIX is not set."
  return 1 2>/dev/null || exit 1
fi

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

echo "Environment variables set successfully."