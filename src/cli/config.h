#pragma once
#include "math/real.h"
#include "math/vec3.h"
#include "sph/viscosity.h"
#include <string>

namespace sph {

// Limits that the command line and the solver both check
constexpr Real min_skin        = Real(0.001);
constexpr Real max_skin        = 1;
constexpr int  max_check_every = 1024;

// All settings of a run
struct Config {
    // Physics. On the command line, h and dt are zero until the input file is read.
    Real      h  = 0;  // smoothing length
    Real      dt = 0;  // time step
    Vec3      grid_origin{};
    Viscosity viscosity{};
    bool      renormalize = true;  // correct the kernel gradients

    // Neighbor search
    bool reuse       = true;       // keep the neighbor list for several steps
    Real skin        = Real(0.1);  // extra search radius as a fraction of 2h, only used with reuse
    int  check_every = 64;         // steps that are launched before the CPU waits for the GPU, only used with reuse

    // Output
    int         log_every = 100;   // steps between two lines of the table, 0 for no table
    int         frames    = 0;     // number of VTK files
    std::string output{};          // name of the VTK file

    // Run
    int         steps = 100;
    std::string input{};           // LS-DYNA keyword file
};

// Settings of the program, filled by main(). A solver does not read them on its
// own, it gets its settings in the constructor.
extern Config config;

// Reads the command line into target. Returns false if --help was given, then
// only the help text is printed.
bool read_arguments(
    int                argc,
    const char* const* argv,
    Config&            target);

} // namespace sph
