#include "cli/config.h"
#include "cli/argparse.h"
#include "io/frames.h"
#include <iostream>

namespace sph {

Config config;

bool read_arguments(
    int                argc,
    const char* const* argv,
    Config&            target) {

    Config& c = target;
    ArgParser parser("hyperion");

    parser.positional("input.k", c.input, "LS-DYNA keyword file");

    parser.option("--steps",  "N",    c.steps,  Range<int>::at_least(1), "number of time steps");
    parser.option("--output", "FILE", c.output, "VTK file, output.vtk if only --frames is given");
    parser.option("--frames", "N",    c.frames, Range<int>::at_least(1), "number of VTK files, 1 if only --output is given");

    parser.option("--h",     "H",  c.h,               Range<Real>::greater_than(0), "smoothing length, by default from the particle volume");
    parser.option("--dt",    "DT", c.dt,              Range<Real>::greater_than(0), "time step, by default from the input file");
    parser.option("--alpha", "A",  c.viscosity.alpha, Range<Real>::at_least(0),     "linear artificial viscosity");
    parser.option("--beta",  "B",  c.viscosity.beta,  Range<Real>::at_least(0),     "quadratic artificial viscosity");
    parser.flag("--no-renormalize", c.renormalize, false, "do not correct the kernel gradients");

    parser.option("--skin",        "S", c.skin,        Range<Real>::between(min_skin, max_skin), "extra search radius as a fraction of 2h");
    parser.option("--check-every", "N", c.check_every, Range<int>::between(1, max_check_every),  "steps launched before the CPU waits for the GPU");
    parser.flag("--no-reuse", c.reuse, false, "rebuild the neighbor list in every step");

    parser.option("--log-every", "N", c.log_every, Range<int>::at_least(0), "steps between two lines of the table, 0 for no table");

    if (!parser.parse(argc, argv)) {
        std::cout << parser.help();
        return false;
    }

    // Each of --output and --frames is enough to get VTK files
    if (c.frames > 0 && c.output.empty()) c.output = "output.vtk";
    if (c.frames == 0 && !c.output.empty()) c.frames = 1;
    if (c.frames > 0) frame_step(c.steps, c.frames, 0);  // throws if there are more frames than steps
    return true;
}

} // namespace sph
