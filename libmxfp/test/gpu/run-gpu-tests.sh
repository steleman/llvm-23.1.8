#!/bin/sh
# Builds and runs the comparisons of libmxfp with an NVIDIA GPU.
#
#   run-gpu-tests.sh <libmxfp.a> [<cuda root> [<nvcc -arch value>]]
#
# <libmxfp.a> is a static libmxfp built for this machine. The CUDA root
# defaults to $CUDA_HOME or /usr/local/cuda, and the architecture to that of
# the first GPU (sm_<major><minor>).
set -e
if [ $# -lt 1 ] || [ ! -f "$1" ]; then
  echo "usage: $0 <libmxfp.a> [<cuda root> [<arch>]]" 1>&2
  exit 2
fi
lib="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
here="$(cd "$(dirname "$0")" && pwd)"
cuda="${2:-${CUDA_HOME:-/usr/local/cuda}}"
arch="${3:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
status=0
for test in gpu_conversions gpu_products; do
  "$cuda/bin/nvcc" -arch="$arch" -O2 -std=c++17 -I"$here/../../include" \
    "$here/$test.cu" "$lib" -lcublasLt -lcublas -o "$out/$test"
  echo "== $test"
  LD_LIBRARY_PATH="$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$out/$test" || status=1
done
exit $status
