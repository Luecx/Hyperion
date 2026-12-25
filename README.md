# Hyperion

A data-oriented CUDA solver for classical solid SPH. The command-line entry point reads an LS-DYNA keyword file.

## Build and run

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/hyperion input.k --steps 100

Optional: `-DSPH_DOUBLE=ON` for FP64; `-DSPH_ENABLE_CUDA=OFF` for CPU math and reader tests.

The executable accepts `hyperion input.k [--steps N] [--h H] [--dt DT] [--alpha A] [--beta B] [--output FILE.vtk] [--frames N]`.
It defaults to 100 steps and no VTK output.

    ./build/hyperion input.k --steps 1000 --output result.vtk --frames 11

Multiple frames include the initial and final states, distributed as evenly
as possible over integer steps. Frame filenames contain the step index, for
example `result_000000.vtk` and `result_001000.vtk`. A single frame keeps
the original final-only behavior and supplied filename. With `--frames` but
no `--output`, the default filename is `output.vtk`. The maximum frame count
is steps + 1. VTK files use the binary legacy POLYDATA format (big-endian
payloads), without third-party I/O dependencies. The field names and file
series layout are unchanged. VTK writing time is reported separately from stepping time.

The reader imports `*NODE`, `*ELEMENT_SPH` (including particle mass),
`*PART`, `*MAT_ELASTIC`, `*MAT_JOHNSON_COOK`, and `*EOS_GRUNEISEN`
(including TITLE forms). Each Johnson-Cook material is paired with its
part's equation of state. The EOS supplies pressure; the strength law supplies
deviatoric stress using a Jaumann elastic predictor and radial return.
The supported Johnson-Cook options are VP=1, RATEOP=0, IT=1, SPALL=3 and
non-eroding failure (EROD=1); the EOS assumes V0=1. Unsupported options
are rejected rather than silently substituted. Zero EFMIN selects 1e-6.
The logarithmic rate factor is clamped below the reference rate.
Plastic strain, damage and spall state persist through spatial sorting and
can be written to VTK.

Known limitation: with D3 != 0, plastic flow at (nearly) zero equivalent stress,
as after melting, has no finite fracture strain and stops the run with an error.

This is a first-order split constitutive update, not a validated reproduction
of the LS-DYNA integrator. `*INITIAL_VELOCITY_NODE` is imported by original
node ID; only global translational velocities are supported (zero rotation
and ICID). Other velocity keywords are rejected. Unspecified particles
start at rest. External loads, bulk viscosity controls, adaptive time stepping
and termination controls
are not applied. The program reports the loading limitation on startup.
Included decks and other element types are rejected.
The default smoothing length is 1.3 times the cube root of the median particle volume
(mass divided by reference density). The constant time step comes from
`*CONTROL_TIMESTEP` if positive, otherwise 0.01 times h in the placeholder units.
Both can be overridden on the command line. The automatic h assumes comparable particle
sizes and a common smoothing length. Input IDs are mapped to internal particle indices.

## Material pipeline

A material is a density plus a set of independent models, chosen at runtime:

    Material(rho).use(Gruneisen{...}).use(SpallCutoff{...}).use(JohnsonCook{...}).use(JohnsonCookDamage{...})
    Material(rho).use(Gruneisen{...})   // no deviatoric stress

Each model is its own kernel. It reads and writes fields and knows no other
model. After momentum and kinematics, every step runs in this order:

| Step | Reads | Writes |
|---|---|---|
| energy | previous `stress` and `density`, gradient, `energy_rate` | `energy` |
| density | gradient | `density` |
| EOS | `density`, `energy` (linear EOS: gradient) | `pressure`, `sound_speed` |
| spall | `pressure` | `pressure`, `failed` |
| strength | gradient, `energy`, `failed` | `deviator`, `plastic_increment`, own state |
| damage | `pressure`, `energy`, `deviator`, `plastic_increment` | `deviator`, `failed`, own state |
| stress | `pressure`, `deviator` | `stress` = `deviator` - `pressure` I |

The order of phases is fixed because it is physical; the order of `use()` calls
is irrelevant. A material has at most one model per phase, needs an EOS, and
damage needs strength. Materials without a strength model keep a zero deviator.
There is one launch per model, not per material: parameters are in a
table indexed by material ID. Models no material uses are not launched.

To add a model:

1. `src/materials/my_model.hpp`: parameter struct (`phase`, `name`, `validate`) and its law as a host/device function.
2. `src/materials/my_model.cu`: the kernel and `launch`; list the file in `CMakeLists.txt`.
3. `src/materials/models.hpp`: declare `launch`; optionally `register_state` with `f.add_state("name")`.
   Registered state is zero-initialized, sorted with the particles and written to VTK.
4. `src/materials/pipeline.cu`: one `add<MyModel>` line.
5. Optional: a parse function in the table of `src/io/material_cards.cpp`.

## Artificial viscosity

Monaghan viscosity between approaching particles is on by default with
alpha = 1 and beta = 2 (`--alpha`, `--beta`; both 0 disables the kernel). Without it
the solver has no shock dissipation. The dissipated kinetic energy is added to the
internal energy. It uses the bulk sound speed from each particle's EOS. The
pair interaction is a separate kernel adding to `acceleration` and `energy_rate`;
further pair interactions can be added in the same way. `test_impact`
compares a 6 km/s aluminium plate impact with the exact Hugoniot state.

## Read the code

- `src/core/math.hpp`: vectors and 3x3 matrices; `types.hpp` holds the number types and `SPH_HD`.
- `src/core/smoothing_kernel.hpp`: the SPH weight function W and its gradient.
- `src/core/gradient_correction.hpp`: repairs SPH gradients where neighbors are missing.
- `src/core/stress_force.hpp`: acceleration and heating caused by stress.
- `src/core/grid_cell.hpp`: cells of the neighbor search grid and their sort keys.
- `src/core/fields.hpp`: all GPU-owned arrays, element types, initial lengths, and lifetime groups.
- `src/core/field.hpp`: generic owning GPU buffer (allocation, capacity, resize, swap).
- `src/solver/solver.cu`: rebuild sequence, physical step sequence, one-time initialization.
- `src/solver/dispatch.cu`: batching, device validity gate and retries, error handling.
- `src/kernels/*.cu`: functions taking only the raw device pointers required; small host launch functions take Fields.
- `src/kernels/launch.hpp`: neighbor list view and thread index shared by the kernels.
- `src/kernels/viscosity.cu`: artificial viscosity.
- `src/kernels/thermodynamics.cu`: energy, density and total stress, common to all materials.
- `src/materials/material.hpp`: phases and runtime material definition.
- `src/materials/pipeline.{hpp,cu}`: builds and runs the ordered material steps.
- `src/materials/<model>.{hpp,cu}`: one law and its kernel per model.
- `src/io/keyword.cpp`: geometry, masses and part-to-material/EOS association.
- `src/io/material_cards.cpp`: one parse function per material or EOS keyword.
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
and validity check share one kernel. On a physical failure, a single
device-side record captures the first detected failing thread, kernel,
attempted physical step, stable internal particle/material IDs, current
state and available trial values. The host prints it at the usual batch
boundary; there are no additional synchronization points. Concurrent
failures within one kernel may select any failing thread. The IDs match VTK,
not the original external keyword node numbering.

## Benchmark settings

    SPH_REUSE=1 SPH_CACHE_GRADIENT=0 ./build/hyperion input.k --steps 100
    SPH_REUSE=1 SPH_CACHE_GRADIENT=1 ./build/hyperion input.k --steps 100
    SPH_REUSE=0 ./build/hyperion input.k --steps 100

SPH_REUSE=0 now uses the same CSR algorithm, but without a skin and with a
rebuild every step. It is not the former direct grid-walk implementation.
This removes a second implementation of each physics kernel and provides a
comparison focused on list reuse.

Defaults: SPH_SKIN=0.1 (fraction of 2h), SPH_CHECK_EVERY=64,
SPH_RENORMALIZE=1, SPH_REUSE=1, SPH_CACHE_GRADIENT=0, SPH_LOG_EVERY=100.
VTK output is written only when `--output` or `--frames` is given.

The correction and weighted-stress launches are now separate for clarity.
See the production correction and density section below for the current formulation. Floating-point
summation order can differ between rebuild schedules. In the console,
rebuild_ms is total setup in the logged interval; sample is the last accepted
physical step. avg GPU is the CUDA event interval divided by accepted steps
(including gaps, rebuilds and skipped kernels), avg wall is wall-clock time.

## Tests

- CPU: math, Morton coordinates, kernel, elastic material, model, keyword reader, Johnson-Cook and Gruneisen material points.
- GPU: sparse grid and exact CSR neighborhood vs brute force, sort ID mapping,
  changed positions, invalid coordinates; rigid translation checks batch
  invalidation and retry; deforming wave checks fresh CSR, reused CSR and cache;
  plate impact checks viscosity, EOS and a strengthless material against the Hugoniot.

GPU compilation/execution must be verified with a CUDA toolkit and device.

### Validation of the initial implementation

The CPU math tests passed in FP32 and FP64. A temporary CPU harness translated
CUDA launches to serial loops and emulated CUDA memory operations and CUB
sort/scan/select. The grid and simulation tests passed in both precisions under
that harness with undefined-behavior checks enabled. This is a control-flow and
numerical reference check only; it does not validate real CUDA compilation,
parallel execution, memory ordering or GPU timings. Run CTest on the CUDA machine.

## Particle trace (debug only)

Set `SPH_TRACE_PARTICLE` to an internal, zero-based particle ID (the ID
printed in the failure report and VTK). The solver writes one CSV row per
active step through the first failing step, without writing VTK files.

    SPH_TRACE_PARTICLE=0 SPH_TRACE_FILE=particle_trace.csv ./build/hyperion input.k --steps 100

This records the pre-drift position, post-momentum velocity, density,
specific energy, stress and history before/after material integration,
buffered and nonzero-gradient neighbor counts, applied correction and
velocity gradient, and a diagnostic recomputation of the moment matrix,
regularized solve failure status and uncorrected gradient. An error flag marks a row
where a solver error was detected; its after-values can be partial.
The particle lookup is refreshed after each spatial sort. Trace buffers
are allocated only when enabled, and copied/written at existing dispatch
boundaries before errors are reported. CSV output and the additional
debug kernels affect timings; do not compare trace-enabled timings to
normal benchmarks. Existing CSV files are overwritten.

With particle tracing enabled, a separate diagnostic GPU field `density_sum`
is recomputed from all masses at the pre-drift geometry:
`rho_sum[i] = m[i]*W(0,h) + sum_j m[j]*W(x[i]-x[j],h)`.
Only neighbors in the physical support 2h contribute, not the skin.
The CSV columns `density_sum` and `density_self` report the sum and the
self term respectively. Compare `density_sum` to `density_before`, since
both refer to the same positions. The sum is uncorrected; it may differ
from material reference density at surfaces and interfaces and is not
used for pressure, forces, or material integration. Normal runs allocate
no density-sum field and launch no density-sum kernel.

## Prescribed density-operator verification

`test_density_formulations` evaluates independent alternatives on prescribed
positions and velocities, not on a coupled force/material simulation:

    cmake -S . -B build-cpu -DSPH_ENABLE_CUDA=OFF
    cmake --build build-cpu -j --target test_density_formulations
    ./build-cpu/test_density_formulations

The columns are raw continuity integration, legacy corrected continuity
integration, new regularized/exponential integration, direct kernel mass sum,
and a candidate position functional
`rho_ref * sum(x) / sum(X)` with a fixed reference-time normalization.
The comparison covers uniform compression of a 9x9x9 lattice at its center,
face and corner, reversal of that deformation, and separation/rejoining of
two particles. The functional candidate is positive for positive mass and
fixed h, reproduces the initial density exactly, and has no path dependence
or runtime state transition. The finite-difference derivative is also tested.
It does NOT eliminate changing support bias at free surfaces; its results
are reported alongside the analytic homogeneous density. A positive and
reversible position functional is not by itself a consistent coupled
SPH discretization; corresponding pressure/force and energy operators
would need independent verification. The position-only candidate is not used
for production.

## Production correction and density evolution

The default renormalization is now a single continuous Tikhonov operator,
not the former inverse/identity fallback:

    B = (M^T M + lambda^2 I)^(-1) M^T
    lambda^2 = (1/64)^2 + (0.01)^2 ||M||_F^2

The symmetric moment M uses the existing weights. A scaled Cholesky solve
evaluates the operator; unsupported modes tend to zero continuously.
The damping constants are initial numerical choices, verified on prescribed
affine and rank-deficient tests, not calibrated for a coupled simulation.
A failed solve is an error, not a switch to an uncorrected gradient.
The correction is used consistently in the existing gradient and adjoint
momentum operator. SPH_RENORMALIZE=0 remains a separate run-wide debug option.
The console column corr.err counts numerical correction failures; the trace
column correction_failed replaces correction_fallback.

The density kernel advances all materials with the frozen-gradient
exponential update, rho_new = rho * exp(-dt * trace(L)). This preserves
positivity in exact arithmetic without a density floor. Nonrepresentable
or nonfinite states still cause a diagnostic error. This is a history-dependent
time integration, NOT the position-only density candidate; exact coupled
energy conservation and large-deformation stability remain to be verified.
