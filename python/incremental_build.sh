#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause

# Invoke from anywhere to perform an incremental build of pycolmap bindings.
# Make sure to install the requirements from pyproject.toml. If colmap is not
# installed globally but in a custom directory, you should set the colmap_DIR
# environment variable, e.g.:
#
#       colmap_DIR=/path/to/cmake/install/prefix pycolmap/incremental_build.sh

set -e

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)

# Build against an explicit COLMAP install, never whatever find_package() hits
# first: a stale system install (e.g. /usr/local) would silently be used.
if [ -z "${colmap_DIR:-}" ]; then
    echo "error: set colmap_DIR to this tree's COLMAP install prefix, e.g." >&2
    echo "  cmake --install build --prefix install && colmap_DIR=\$PWD/install $0" >&2
    exit 1
fi

# uv installs into the active virtual environment (create one with `uv venv`).
uv pip install \
    --no-build-isolation \
    --config-settings build-dir="$script_dir/build" \
    -v \
    -e "$script_dir/.."

# Symlink the compiled _core extension into the source tree so that the
# editable install (which adds python/ to sys.path) can find it.
site_pkg=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
core_so=$(ls -t "$site_pkg/pycolmap"/_core*.so 2>/dev/null | head -1)
if [ -n "$core_so" ]; then
    ln -sf "$core_so" "$script_dir/pycolmap/"
fi
