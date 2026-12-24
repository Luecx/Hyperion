# Hyperion

A data-oriented CUDA solver for classical solid SPH. The initial benchmark is a dimensionless elastic wave.

## Build and run

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/sph_demo 4

Optional: `-DSPH_DOUBLE=ON` for FP64; `-DSPH_ENABLE_CUDA=OFF` for CPU math tests only.

## Read the code

- `src/core/fields.hpp`: all GPU-owned arrays, element types, initial lengths, and lifetime groups.
- `src/core/field.hpp`: generic owning GPU buffer (allocation, capacity, resize, swap).
- `src/solver/solver.cu`: rebuild sequence, physical step sequence, one-time initialization.
- `src/solver/dispatch.cu`: batching, device validity gate and retries, error handling.
- `src/kernels/*.cu`: functions taking only the raw device pointers required; small host launch functions take Fields.
- `src/materials/elastic.cu`: one particle material update.
- `src/io/vtk.cpp`: downloads and writes output.
- `src/solver/profiling.*`: timing only.

Persistent particle state is spatially sorted with a fused gather kernel. All
sort buffers and CUB scratch storage are retained. The sparse grid is represented
by keys and cell offsets, with cached neighboring cell indices. The particle
neighbor list is CSR with 64-bit offsets. Dynamic fields retain their allocations
until more capacity is required. The gradient cache, when enabled, is refreshed
for the current geometry; it is not reused across physical steps.

The GPU flags the list stale once a particle moves at least 0.49 * skin from
its reference position. Later queued steps cannot perform physics until a rebuild;
the host counts committed steps and retries skipped steps. The position update
and validity check share one kernel.

## Benchmark settings

    SPH_REUSE=1 SPH_CACHE_GRADIENT=0 ./build/sph_demo 4
    SPH_REUSE=1 SPH_CACHE_GRADIENT=1 ./build/sph_demo 4
    SPH_REUSE=0 ./build/sph_demo 4

SPH_REUSE=0 now uses the same CSR algorithm, but without a skin and with a
rebuild every step. It is not the former direct grid-walk implementation.
This removes a second implementation of each physics kernel and provides a
comparison focused on list reuse.

Defaults: SPH_SKIN=0.1 (fraction of 2h), SPH_CHECK_EVERY=64,
SPH_RENORMALIZE=1, SPH_REUSE=1, SPH_CACHE_GRADIENT=0, SPH_LOG_EVERY=100.
The program overwrites wave_*.vtk with each run.

The correction and weighted-stress launches are now separate for clarity.
The spatial and physical discretization is otherwise unchanged. Floating-point
summation order can differ between rebuild schedules. In the console,
rebuild_ms is total setup in the logged interval; sample is the last accepted
physical step. avg GPU is the CUDA event interval divided by accepted steps
(including gaps, rebuilds and skipped kernels), avg wall is wall-clock time.

## Tests

- CPU: math, Morton coordinates, kernel, elastic material, model.
- GPU: sparse grid and exact CSR neighborhood vs brute force, sort ID mapping,
  changed positions, invalid coordinates; rigid translation checks batch
  invalidation and retry; deforming wave checks fresh CSR, reused CSR and cache.

GPU compilation/execution must be verified with a CUDA toolkit and device.

### Validation of the initial implementation

The CPU math tests passed in FP32 and FP64. A temporary CPU harness translated
CUDA launches to serial loops and emulated CUDA memory operations and CUB
sort/scan/select. The grid and simulation tests passed in both precisions under
that harness with undefined-behavior checks enabled. This is a control-flow and
numerical reference check only; it does not validate real CUDA compilation,
parallel execution, memory ordering or GPU timings. Run CTest on the CUDA machine.
