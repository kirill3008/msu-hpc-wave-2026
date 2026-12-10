#!/bin/bash
# Run on the frontend; compilation only. No system libraries are replaced.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
mkdir -p toolchains/src build
cd toolchains/src
curl -fL --connect-timeout 15 --max-time 120 -o ucx-1.14.1.tar.gz \
  https://github.com/openucx/ucx/releases/download/v1.14.1/ucx-1.14.1.tar.gz
echo 'baa0634cafb269a3112f626eb226bcd2ca8c9fcf0fec3b8e2a3553baad5f77aa  ucx-1.14.1.tar.gz' \
  | sha256sum -c -
tar -xzf ucx-1.14.1.tar.gz
cd ucx-1.14.1
./configure --prefix="$root/toolchains/ucx-1.14.1" \
  --with-cuda=/usr/local/cuda-10.2 --without-java --without-go --without-rocm \
  --without-gdrcopy --disable-numa --enable-mt > "$root/build/ucx-configure.log" 2>&1
make -j2 > "$root/build/ucx-make.log" 2>&1
make install > "$root/build/ucx-install.log" 2>&1
