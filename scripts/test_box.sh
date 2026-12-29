#!/usr/bin/env bash
# Quantizer and routing tests on the box's RTX 3050 Ti. Same PyTorch as the B300 image.
set -euo pipefail
cd "$(dirname "$0")/.."
BOX=${BME_BOX:-box}
R=Projects/bme-lite
COPYFILE_DISABLE=1 tar --no-xattrs -czf - setup.py csrc bmoe/*.py bench tests | ssh "$BOX" "mkdir -p $R/build && rm -rf $R/csrc && tar xzf - -C $R && ln -sfn ../blackwell-moe-engine/third_party $R/third_party"
ssh "$BOX" "docker run --rm --gpus all -e BME_LITE=1 -e NVIDIA_DISABLE_REQUIRE=1 -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu --entrypoint bash -v \$HOME/Projects:/p -w /p/bme-lite bmedev:cu130 -c \
  'python3 setup.py build_ext --inplace > build/ext.log 2>&1 || { grep -E \"error|fatal\" build/ext.log | cut -c1-300 | head -20; exit 1; }; python3 -m pytest tests -q ${*:-} 2>&1 | tail -30'"
mkdir -p build/lite && scp -q "$BOX:$R/bmoe/_C*.so" build/lite/
