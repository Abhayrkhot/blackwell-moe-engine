#!/usr/bin/env bash
# Sync to the build box, compile for sm_103a in Docker (free, no Modal credit), copy the extension back.
#   scripts/build.sh            build
#   scripts/build.sh pytest -q  build, then run a command on the box's own GPU (quantizer and routing only)
set -euo pipefail
cd "$(dirname "$0")/.."
BOX=${BME_BOX:-box}
REMOTE=Projects/blackwell-moe-engine
COPYFILE_DISABLE=1 tar --no-xattrs -czf - --exclude=.git --exclude='*.so' --exclude=build --exclude=third_party --exclude=__pycache__ --exclude=results . \
  | ssh "$BOX" "mkdir -p $REMOTE && rm -rf $REMOTE/csrc && tar xzf - -C $REMOTE && cd $REMOTE/third_party/cutlass && \
    git checkout -q include && git apply ../../patches/cutlass-4.9.1-prefetch.patch"
CMD=${*:-true}
ssh "$BOX" "cd $REMOTE && docker run --rm --gpus all -e NVIDIA_DISABLE_REQUIRE=1 -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu -e MAX_JOBS=12 --entrypoint bash \
  -v \$PWD:/work -w /work bmedev:cu130 -c \
  'python3 setup.py build_ext --inplace > build/ext.log 2>&1 || { grep -E \"error|fatal\" build/ext.log | cut -c1-400 | head -30; exit 1; }; $CMD'"
scp -q "$BOX:$REMOTE/bmoe/_C*.so" bmoe/
