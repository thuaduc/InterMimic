#!/bin/sh
set -e

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="$REPO_ROOT/isaacgym/src:$REPO_ROOT:$PYTHONPATH"

# gymtorch JIT-compiles a C++ extension on first run. On conda envs the Python
# headers (e.g. crypt.h from libxcrypt) live in $CONDA_PREFIX/include but are not
# on the compiler search path, causing "fatal error: crypt.h: No such file".
# Export them here so the ninja/g++ subprocess can find them.
if [ -n "$CONDA_PREFIX" ]; then
    export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
fi

# Visualization: set HEADLESS=1 to run without a viewer (no DISPLAY needed).
# Leave unset to open the Isaac Gym viewer (requires an X display / VNC).
HEADLESS_FLAG=""
if [ "${HEADLESS:-0}" != "0" ]; then
    HEADLESS_FLAG="--headless"
fi

python -m intermimic.run \
    --task InterMimic \
    --cfg_env isaacgym/src/intermimic/data/cfg/behave_yogamat_test.yaml \
    --cfg_train isaacgym/src/intermimic/data/cfg/train/rlg/behave_yogamat.yaml \
    --test \
    --play_dataset \
    ${HEADLESS_FLAG} \
    --num_envs 4
