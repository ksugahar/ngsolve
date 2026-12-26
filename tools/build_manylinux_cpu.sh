#!/usr/bin/env bash
# Build the paired CPython 3.12 CPU wheels inside manylinux_2_28 x86_64.
# Usage: build_manylinux_cpu.sh NETGEN NGSOLVE WORK OUTPUT [JOBS] [intel]
set -Eeuo pipefail

netgen=$(realpath "$1")
ngsolve=$(realpath "$2")
work=$(realpath -m "$3")
out=$(realpath -m "$4")
jobs=${5:-16}
compiler=${6:-intel}
if [[ $compiler != intel ]]; then
    printf 'Unsupported compiler: %s (expected intel)\n' "$compiler" >&2
    exit 2
fi
test "$(uname -m)" = x86_64
test -x /opt/python/cp312-cp312/bin/python
test ! -e "$out/wheelhouse"
mkdir -p "$work" "$out/wheelhouse" "$out/unrepaired"
ng_sha=$(git -C "$netgen" rev-parse HEAD)
ngs_sha=$(git -C "$ngsolve" rev-parse HEAD)
test "$(git -C "$ngsolve" rev-parse HEAD:external_dependencies/netgen)" = "$ng_sha"
printf 'netgen=%s\nngsolve=%s\n' "$ng_sha" "$ngs_sha" > "$out/sources.txt"

export CMAKE_BUILD_PARALLEL_LEVEL=$jobs CMAKE_GENERATOR=Ninja
unset NETGEN_ARCH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_INTERFACE_LAYER=LP64 MKL_THREADING_LAYER=SEQUENTIAL
export PYTHONDONTWRITEBYTECODE=1
# Preserve the baseline ABI and strip job paths in both SDKs.
export CFLAGS="-march=x86-64 -ffile-prefix-map=$netgen=. -ffile-prefix-map=$ngsolve=. -ffile-prefix-map=$work=."
export CXXFLAGS="$CFLAGS"
jit=()
if [[ $compiler == intel ]]; then
    export CC=icx CXX=icpx
    export CFLAGS="$CFLAGS -fp-model=precise -static-intel"
    export CXXFLAGS="$CXXFLAGS -fp-model=precise -static-intel"
    # GNU ld traces every archive and each extracted member with two -t options.
    export LDFLAGS="-Wl,-t,-t"
    jit=(-Ccmake.define.NGSOLVE_WHEEL_GNU_JIT=ON)
fi
"$CC" --version > "$out/compiler.txt"

/opt/python/cp312-cp312/bin/python -m venv "$work/venv"
py=$work/venv/bin/python
export PATH="$work/venv/bin:$PATH" CMAKE_PREFIX_PATH="$work/venv"
export LD_LIBRARY_PATH="$work/venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$py" -m pip install build==1.6.1 auditwheel==6.8.2 patchelf==0.19.3.0 \
    scikit-build-core==1.1.2 nanobind==3.1.0 cmake==3.31.10 ninja==1.13.2 \
    numpy==2.5.5 netgen-occt-devel==8.0.1.2 mkl==2026.2.2 mkl-devel==2026.2.2
"$py" -m pip freeze > "$out/build-freeze.txt"
inc=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
common=(-Ccmake.define.Python3_EXECUTABLE="$py" -Ccmake.define.Python3_INCLUDE_DIR="$inc"
        -Ccmake.define.CMAKE_MAKE_PROGRAM="$work/venv/bin/ninja" -Ccmake.define.USE_CCACHE=OFF
        -Ccmake.define.USE_NATIVE_ARCH=OFF)
repair=(--plat manylinux_2_28_x86_64 --exclude 'libTK*' --exclude 'libngcore.so*' --exclude 'libnglib.so*')
"$py" -m build --wheel --no-isolation -Cbuild.verbose=true --outdir "$out/unrepaired" \
    -Cbuild-dir="$work/netgen" "${common[@]}" -Ccmake.define.USE_GUI=OFF -Ccmake.define.USE_MPI=ON -Ccmake.define.USE_METIS=ON \
    -Ccmake.define.OPENMPI_INCLUDE_DIR=/opt/openmpi/include -Ccmake.define.MPICH_INCLUDE_DIR=/opt/mpich/include "$netgen" 2>&1 | tee "$out/netgen-build.log"
"$py" -m auditwheel repair "${repair[@]}" -w "$out/wheelhouse" "$out"/unrepaired/netgen_mesher_radia-*.whl
"$py" -m pip install --no-deps "$out"/wheelhouse/netgen_mesher_radia-*.whl

netgen_cmake=$("$py" -c 'from netgen.config import get_cmake_dir; print(get_cmake_dir())')
mkl_rt=$(find "$work/venv/lib" -maxdepth 1 -name 'libmkl_rt.so.*' -type f -print -quit)
test -f "$mkl_rt"
export NGSOLVE_BLAS_REQUIREMENT='mkl==2026.2.2'
"$py" -m build --wheel --no-isolation -Cbuild.verbose=true --outdir "$out/unrepaired" \
    -Cbuild-dir="$work/ngsolve" "${common[@]}" -Ccmake.define.USE_SUPERBUILD=OFF \
    "${jit[@]}" -Ccmake.define.USE_CUDA=OFF -Ccmake.define.USE_UMFPACK=OFF -Ccmake.define.BUILD_STUB_FILES=OFF \
    -Ccmake.define.Netgen_DIR="$netgen_cmake" -Ccmake.define.USE_MKL=ON \
    -Ccmake.define.MKL_ROOT="$work/venv" -Ccmake.define.MKL_LINK=sdl \
    -Ccmake.define.LAPACK_LIBRARIES="$mkl_rt" "$ngsolve" 2>&1 | tee "$out/ngsolve-build.log"
grep -F "$mkl_rt" "$work/ngsolve/CMakeCache.txt" > "$out/mkl-link.txt"
"$py" -m auditwheel repair "${repair[@]}" --exclude 'libnanobind.so*' --exclude 'libmkl_*' --exclude 'libiomp5.so' \
    -w "$out/wheelhouse" "$out"/unrepaired/ngsolve_radia-*.whl
if [[ $compiler == intel ]]; then
    "$py" "$ngsolve/tools/add_intel_wheel_notices.py" "$out" "$work/notice-wheels"
    mv "$work"/notice-wheels/*.whl "$out/wheelhouse/"
    mv "$work/notice-wheels/NOTICE-REPACK.json" "$out/"
fi
for wheel in "$out"/wheelhouse/*.whl; do
    printf '\n== %s ==\n' "$(basename "$wheel")"
    "$py" -m auditwheel show "$wheel"
    if "$py" -m zipfile -l "$wheel" | grep -E '(^|/|[[:space:]])lib(python|mpi|mpich)[^/]*[.]so'; then
        echo "The wheel unexpectedly includes a Python or MPI runtime" >&2
        exit 1
    fi
done > "$out/auditwheel-show.txt" 2>&1
(cd "$out/wheelhouse"; sha256sum *.whl) > "$out/wheels.sha256"
