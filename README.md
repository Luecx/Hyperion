# Hyperion

A data-oriented CUDA solver for classical solid SPH. The command-line entry point reads an LS-DYNA keyword file.

## Build and run

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/hyperion input.k --steps 100

Optional: `-DSPH_DOUBLE=ON` for FP64; `-DSPH_ENABLE_CUDA=OFF` for CPU math and reader tests.

The materials use `cuda::std::variant`, which needs CUDA 12.5 or newer (CCCL 2.4).
The CPU tests need these headers as well, but no GPU and no compiler from NVIDIA.
CMake finds them in an installed toolkit. Without one, get only the headers:

    pip install --target cccl nvidia-cuda-cccl
    cmake -S . -B build-cpu -DSPH_ENABLE_CUDA=OFF -DSPH_CCCL_INCLUDE_DIR=$PWD/cccl/nvidia/cu13/include/cccl

The input file is required. `--help` lists all options:

| Option | Default | Meaning |
|---|---|---|
| `--steps N` | 100 | number of time steps |
| `--output FILE` | none | VTK file, `output.vtk` if only `--frames` is given |
| `--frames N` | none | number of VTK files, 1 if only `--output` is given |
| `--h H` | particle volume | smoothing length |
| `--dt DT` | input file | time step |
| `--alpha A`, `--beta B` | 1, 2 | artificial viscosity |
| `--no-renormalize` | | do not correct the kernel gradients |
| `--skin S` | 0.1 | extra search radius as a fraction of 2h, 0.001 to 1 |
| `--no-reuse` | | rebuild the neighbor list in every step |
| `--log-every N` | 100 | steps between two lines of the table, 0 for no table |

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
start at rest. `*BOUNDARY_SPC_NODE` locks the translation of a node in global
coordinates, several cards for one node add up. Locked rotations have no effect,
because SPH particles do not rotate. Other coordinate systems and the other
`*BOUNDARY_SPC` keywords are rejected. The constraint codes in `*NODE` are not read.
External loads, bulk viscosity controls, adaptive time stepping
and termination controls
are not applied. The program reports the loading limitation on startup.
Included decks and other element types are rejected.
The default smoothing length is 1.3 times the cube root of the median particle volume
(mass divided by reference density). The constant time step comes from
`*CONTROL_TIMESTEP` if positive, otherwise 0.01 times h in the placeholder units.
Both can be overridden on the command line. The automatic h assumes comparable particle
sizes and a common smoothing length. Input IDs are mapped to internal particle indices.

## One time step

```text
FIELDS

  symbol  field                meaning                            kept?
  ------  -------------------  ---------------------------------  --------
  x       position             position                           yes
  v       velocity             velocity                           yes
  vp      prescribed_velocity  given velocity, NaN if free        yes
  m       mass                 mass, never changes                yes
  rho     density              density                            yes
  e       energy               internal energy per mass           yes
  p       pressure             pressure, positive in compression  yes
  c       sound_speed          speed of sound                     yes
  s       deviator             stress without pressure            yes
  sigma   stress               total stress                       yes
  eps     material_state       plastic strain                     yes
  D       material_state       damage, from 0 to 1                yes
  failed  failed               material has failed                yes
  B       correction           correction of the kernel gradient  computed
  S       weighted_stress      stress prepared for the forces     computed
  a       acceleration         acceleration                       computed
  q       energy_rate          heat from viscosity                computed
  L       velocity_grad        velocity gradient                  computed
  deps    plastic_increment    plastic strain of this step        computed


ONE TIME STEP                             (*) loop over the neighbors j

  Neighbors (*)
      |     Finds all particles close enough to interact. The list includes
      |     a small margin, so it stays valid for several steps. It is only
      |     built again once a particle has moved too far.
      |
      |  neighbor list
      v
  Correction (*)
      |     B = [ sum_j m_j/rho_i (x_j - x_i) gradW ]^-1
      |
      |     SPH computes derivatives as sums over the neighbors. At a surface
      |     half of them are missing, so the result is wrong there. The sum in
      |     brackets measures this error: it is the identity if everything is
      |     fine. Multiplying a derivative by its damped inverse B repairs it.
      |     Without enough neighbors B goes to zero instead of growing very
      |     large.
      |
      |  B
      v
  Weighted stress
      |     S = sigma B / rho^2
      |
      |     The part of the force that depends on one particle only. It is
      |     computed once per particle here, instead of once for every pair
      |     in the force loop. It has no physical meaning of its own.
      |
      |  S
      v
  Forces (*)
      |     a = sum_j m_j (S_i + S_j - Pi) gradW
      |     q = sum_j m_j/2 Pi (v_i - v_j) . gradW
      |
      |     Balance of momentum: differences in stress accelerate the
      |     material. Particles push each other apart under pressure and pull
      |     together under tension. Pi is the artificial viscosity, a friction
      |     between approaching particles that keeps shocks stable. The motion
      |     it takes away returns as heat q.
      |
      |  a, q
      v
  Velocity
      |     v = v + dt a
      |     v = vp in directions where vp is given
      |
      |     Newton's law: the acceleration changes the velocity. A direction
      |     with a boundary condition does not react to forces, it keeps the
      |     velocity vp. With vp = 0 the particle stays in place, which gives
      |     a clamped edge, a wall or a plane of symmetry.
      |
      |  v
      v
  Kinematics (*)
      |     L = [ sum_j m_j/rho_i (v_j - v_i) gradW ] B
      |
      |     How the velocity changes in space, and thus how the material
      |     deforms. L contains three things: the change of volume (its trace),
      |     the change of shape and the rotation. All following steps up to the
      |     total stress work on each particle alone.
      |
      |  L
      v
  Energy
      |     e = e + dt (sigma : L / rho + q)
      |
      |     Balance of energy: the work done by the stress while the material
      |     deforms, plus the heat from viscosity.
      |
      |  e
      v
  Density
      |     rho = rho exp(-dt tr L)
      |
      |     Balance of mass: compression raises the density, expansion lowers
      |     it. The exponential keeps it positive.
      |
      |  rho
      v
  Material
      |     Turns the deformation into stress. Pressure (change of volume) and
      |     deviator (change of shape) are computed separately. A material only
      |     runs the models it uses.
      |
      +-- Equation of state    p, c = f(rho, e)
      |                        Pressure from density and energy.
      |
      +-- Spall                p below the limit: failed
      |                        The material tears under strong tension. After
      |                        that it can only be compressed, not pulled.
      |
      +-- Strength             s = elastic step with L, limited by the yield stress
      |                        Resistance against a change of shape. Whatever
      |                        exceeds the yield stress becomes permanent
      |                        deformation: deps, added up in eps.
      |
      +-- Damage               D = D + deps / fracture strain
      |                        Plastic deformation uses up the material. At
      |                        D = 1 it has failed and s stays zero.
      |
      |  p, c, s, eps, deps, D, failed
      v
  Total stress
      |     sigma = s - p I
      |
      |     Puts both parts together again. Forces and energy use this stress
      |     in the next time step.
      |
      |  sigma
      v
  Position
      |     x = x + dt v
      |
      |     Uses the new velocity, which makes the time integration more
      |     stable. Also checks whether the neighbor list is still valid.
      |
      |  x
      v
  Check
      |     All values finite, rho > 0, x inside the grid? If not, the
      |     simulation stops with an error message.
      |
      +--> next time step
```

## Materials

A material is a density and a list of models, put together at runtime:

    Material(rho).add(Gruneisen{...}).add(SpallCutoff{...}).add(JohnsonCook{...}).add(JohnsonCookDamage{...})
    Material(rho).add(Gruneisen{...})   // no deviatoric stress
    Material(1000).add(TaitEos{1480}).add(NewtonianViscosity{1e-3})   // water in SI units

Every model has the same three things:

    static constexpr int state_size;                              // values it keeps per particle
    SPH_HD void init  (const MaterialPoint& p, State state) const; // start values
    SPH_HD void update(const MaterialPoint& p, State state) const; // one time step

`MaterialPoint` holds references to everything a model can read or change in one
particle, for example density, pressure and deviator. `State` holds the values that
only this model keeps, for example the plastic strain.

There is one kernel, `src/materials/material.cu`. For each particle it runs the
models of its material in the order in which they were added. Each model sees the
results of the ones before it, so the order matters:

1. equation of state
2. spall
3. strength, or viscosity for a fluid
4. damage

**The order is not checked.** Neither is a missing or a second equation of state.
A wrong list runs, but computes something wrong. The keyword reader always uses the
order above. Without a strength model the deviator stays zero.

`TaitEos` and `NewtonianViscosity` describe a weakly compressible fluid. The pressure
depends on the density only, the deviator on the current velocity gradient. They can
only be used from C++, there is no keyword for them yet. The artificial viscosity
acts on fluids as well, and it is usually much stronger than the real one.

Each particle gets as many state values as the largest material needs. They are
sorted with the particles and written to VTK under the names in `state_names`.

To add a model:

1. `src/materials/my_model.h`: a struct with its parameters, `state_size`, `state_names`,
   `init`, `update` and `validate`, which throws if a parameter is invalid.
2. `src/materials/material.h`: include the header and add the name to `MaterialModel`.
3. Optional: a parse function in the table of `src/io/material_cards.cpp`.

## Boundary conditions

Each particle has a `prescribed_velocity` with one value for x, y and z. NaN means that
the direction is free, which is the default. Any other value is the velocity that the
particle keeps in this direction during the whole run, no matter which forces act on it:

    const Real free = nan_real;
    model.add_particle({x, v, mass, material, {0, 0, 0}});           // clamped
    model.add_particle({x, v, mass, material, {0, free, free}});     // plane of symmetry at constant x
    model.add_particle({x, v, mass, material, {0, 0, Real(-0.1)}});  // piston

The value replaces the initial velocity as well. The velocity update applies it, see
`src/solver/integration_velocity.cu`. A wall is a solid whose particles are clamped. It
should be two to three particles thick, so that nothing slips through.

## Artificial viscosity

Monaghan viscosity between approaching particles is on by default with
alpha = 1 and beta = 2 (`--alpha`, `--beta`; both 0 switches it off). Without it
the solver has no shock dissipation. The dissipated kinetic energy is added to the
internal energy. It uses the bulk sound speed from each particle's EOS. It
is computed together with the stress forces in `src/sph/forces.cu`, in one loop
over the neighbors. `test_impact`
compares a 6 km/s aluminium plate impact with the exact Hugoniot state.

## Read the code

- `src/math/`: `Real`, `Vec3`, `Mat3`, `Sym3`, `finite` and the smoothing kernel.
- `src/data/field.h`: `Field<T>`, one array with a CPU and a GPU side and the copies between them.
- `src/data/fields.h`: all particle fields and the list of those that are sorted.
- `src/grid/`: `ParticleOrder` (Morton order), `CellGrid` (sparse grid) and `NeighborList`. Each class owns its fields and its CUB workspace.
- `src/sph/*.h`: the SPH formulas.
- `src/sph/*.cu`: sums over neighbors: gradient correction, forces (stress and artificial viscosity), velocity gradient.
- `src/solver/solver.cu`: main loop, rebuild sequence, physical step sequence, one-time initialization.
- `src/solver/integration_*.cu`: velocity, energy, density, total stress and position, one kernel per file.
- `src/solver/check_state.cu`: the only check for invalid particles, once per step, with all error codes and messages.
- `src/materials/material_point.h`: what a model can see of one particle, and its own state.
- `src/materials/material.h`: the list of all models, and the material as a list of models.
- `src/materials/material.cu`: the one kernel that runs all materials.
- `src/materials/<model>.h`: one law per model.
- `src/cli/argparse.h`: small command line parser.
- `src/cli/config.{h,cpp}`: `Config` with all settings and the options that fill it.
- `src/io/keyword.cpp`: geometry, masses and part-to-material/EOS association.
- `src/io/material_cards.cpp`: one parse function per material or EOS keyword.
- `src/io/vtk.cpp`: downloads and writes output.
- `src/solver/profiling.*`: timing only.

Kernels take a `Field` by value and read it with `field.gpu()[i]`. The copy only
holds the pointers and frees nothing.

Persistent particle state is spatially sorted, with one kernel launch per field
and one buffer per data type. All buffers and CUB workspaces are retained.
The sparse grid is represented by keys and cell offsets, with cached neighboring
cell indices. The particle neighbor list is CSR with 64-bit offsets. Dynamic
fields retain their allocations until more capacity is required.

Each step rebuilds the neighbor list if necessary, runs all kernels, checks the
state, and then waits for the GPU once. The CPU reads one small `SolverStatus`:
the first error, and whether the next step needs a new neighbor list. This is the
case once a particle has moved at least 0.49 * skin from its reference position,
which the kernel of the position update checks.

Errors are checked in one place: `check_state` runs at the end of each step, and
once for the initial state before the first sort. It checks velocity, energy,
density, stress and position. The other kernels check nothing. A function
without a valid result, for example an equation of state beyond its compression
pole, writes NaN, which reaches the checked state in the same step. The host
reads the first error at the end of the step and reports it, for example
"step 5, particle 42: nonpositive or nonfinite density". If several particles
fail in the same step, any of them may be reported. The IDs match VTK, not the
original external keyword node numbering.

## Benchmark settings

    ./build/hyperion input.k --steps 100
    ./build/hyperion input.k --steps 100 --no-reuse

`--no-reuse` uses the same CSR algorithm, but without a skin and with a
rebuild every step. It is not the former direct grid-walk implementation.
This removes a second implementation of each physics kernel and provides a
comparison focused on list reuse.

VTK output is written only when `--output` or `--frames` is given.

The correction and weighted-stress launches are now separate for clarity.
See the production correction and density section below for the current formulation. Floating-point
summation order can differ between rebuild schedules. In the console,
rebuild_ms is total setup in the logged interval; sample is the last step.
avg GPU is the CUDA event interval divided by its steps (including gaps and rebuilds), avg wall is wall-clock time.

## Tests

- CPU: command line options, math, Morton coordinates, kernel, elastic material, model, keyword reader with boundary conditions, Johnson-Cook, Gruneisen, Tait and Newtonian material points.
- GPU: sparse grid and exact CSR neighborhood vs brute force, sort ID mapping,
  changed positions, invalid coordinates; clamped, sliding and moving boundaries; every error of `check_state`, triggered on purpose; rigid translation checks
  the rebuilds and the number of steps; deforming wave checks fresh and reused CSR;
  plate impact checks viscosity, EOS and a strengthless material against the Hugoniot.

GPU compilation/execution must be verified with a CUDA toolkit and device.

### Validation of the initial implementation

The CPU math tests passed in FP32 and FP64. A temporary CPU harness translated
CUDA launches to serial loops and emulated CUDA memory operations and CUB
sort/scan/select. The grid and simulation tests passed in both precisions under
that harness with undefined-behavior checks enabled. This is a control-flow and
numerical reference check only; it does not validate real CUDA compilation,
parallel execution, memory ordering or GPU timings. Run CTest on the CUDA machine.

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
momentum operator. `--no-renormalize` remains a separate run-wide debug option.

The density kernel advances all materials with the frozen-gradient
exponential update, rho_new = rho * exp(-dt * trace(L)). This preserves
positivity in exact arithmetic without a density floor. Nonrepresentable
or nonfinite states still cause a diagnostic error. This is a history-dependent
time integration, NOT the position-only density candidate; exact coupled
energy conservation and large-deformation stability remain to be verified.
