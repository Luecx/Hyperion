#include "cli/config.h"
#include "io/keyword.h"
#include "io/frames.h"
#include "solver/solver.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv) try {
    using namespace sph;
    using Clock = std::chrono::steady_clock;

    if (!read_arguments(argc, argv, config)) return 0;
    const int steps = config.steps, frames = config.frames;

    auto start = Clock::now();
    auto input = read_keyword(config.input, config.h, config.dt);
    config.h  = input.h;
    config.dt = input.dt;
    auto loaded = Clock::now();

    auto moving = std::count_if(input.model.particles().begin(), input.model.particles().end(),
        [](const Particle& p) { return p.velocity.x() != 0 || p.velocity.y() != 0 || p.velocity.z() != 0; });
    std::cout << "Hyperion | " << config.input << '\n'
              << "Particles with nonzero initial velocity: " << moving << '\n'
              << "External loads and termination controls are not applied. Constitutive update is not LS-DYNA validated.\n"
              << "Particles: " << input.model.particles().size()
              << " | Materials: " << input.model.materials().size()
              << " | h: " << config.h << " | dt: " << config.dt
              << " | Steps: " << steps << " | VTK frames: " << frames << '\n'
              << "Read [s]: " << std::chrono::duration<double>(loaded-start).count() << std::endl;

    Solver solver(input.model, config);
    auto initialized = Clock::now();
    double stepping_seconds = 0, output_seconds = 0;
    int completed = 0;
    auto advance = [&](int target) {
        if (target == completed) return;
        auto t = Clock::now();
        solver.run(target-completed);
        stepping_seconds += std::chrono::duration<double>(Clock::now()-t).count();
        completed = target;
    };

    for (int frame=0; frame<frames; ++frame) {
        advance(frame_step(steps,frames,frame));
        auto filename = frame_path(config.output,steps,frames,frame);
        auto t = Clock::now();
        solver.write_vtk(filename);
        const double seconds = std::chrono::duration<double>(Clock::now()-t).count();
        output_seconds += seconds;
        std::cout << "VTK " << frame+1 << "/" << frames << " | step " << completed
                  << " | time " << double(completed)*double(config.dt)
                  << " | " << filename << " | " << seconds << " s" << std::endl;
    }
    advance(steps);

    std::cout << "GPU initialization [s]: " << std::chrono::duration<double>(initialized-loaded).count()
              << "\nStepping [s]: " << stepping_seconds
              << "\nVTK output [s]: " << output_seconds
              << "\nMean step [ms]: " << stepping_seconds*1000/steps << '\n';

    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
