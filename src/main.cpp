#include "io/keyword.hpp"
#include "io/frames.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv) try {
    using namespace sph;
    using Clock = std::chrono::steady_clock;

    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: hyperion input.k [--steps N] [--h H] [--dt DT] [--alpha A] [--beta B] [--output FILE.vtk] [--frames N]\n";
        return argc < 2 ? 1 : 0;
    }

    const std::string path = argv[1];
    int steps = 100;
    int frames = 0;
    Real h = 0, dt = 0;
    Viscosity viscosity;
    std::string output;

    for (int i = 2; i < argc; ++i) {
        std::string option = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
        std::string value = argv[++i];
        size_t end = 0;
        if (option == "--steps") {
            steps = std::stoi(value, &end);
            if (end != value.size() || steps <= 0) throw std::invalid_argument("invalid step count");
        } else if (option == "--frames") {
            frames = std::stoi(value, &end);
            if (end != value.size() || frames <= 0) throw std::invalid_argument("invalid frame count");
        } else if (option == "--h" || option == "--dt") {
            Real v = Real(std::stod(value, &end));
            if (end != value.size() || !sph::finite(v) || v <= 0)
                throw std::invalid_argument("invalid value for " + option);
            if (option == "--h") h = v;
            else dt = v;
        } else if (option == "--alpha" || option == "--beta") {
            Real v = Real(std::stod(value, &end));
            if (end != value.size() || !sph::finite(v) || v < 0)
                throw std::invalid_argument("invalid value for " + option);
            (option == "--alpha" ? viscosity.alpha : viscosity.beta) = v;
        } else if (option == "--output") {
            output = value;
        } else {
            throw std::invalid_argument("unknown option: " + option);
        }
    }

    if (frames > 0 && output.empty()) output = "output.vtk";
    if (!output.empty() && frames == 0) frames = 1;
    if (frames > 0) frame_step(steps, frames, 0); // validate before loading

    auto start = Clock::now();
    auto input = read_keyword(path, h, dt);
    auto loaded = Clock::now();

    auto moving = std::count_if(input.model.particles().begin(), input.model.particles().end(),
        [](const Particle& p) { return p.velocity.x != 0 || p.velocity.y != 0 || p.velocity.z != 0; });
    std::cout << "Hyperion | " << path << '\n'
              << "Particles with nonzero initial velocity: " << moving << '\n'
              << "External loads and termination controls are not applied. Constitutive update is not LS-DYNA validated.\n"
              << "Particles: " << input.model.particles().size()
              << " | Materials: " << input.model.materials().size()
              << " | h: " << input.h << " | dt: " << input.dt
              << " | Steps: " << steps << " | VTK frames: " << frames << '\n'
              << "Read [s]: " << std::chrono::duration<double>(loaded-start).count() << std::endl;

    Solver solver(input.model, {input.h, input.dt, {}, viscosity});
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
        auto filename = frame_path(output,steps,frames,frame);
        auto t = Clock::now();
        solver.write_vtk(filename);
        const double seconds = std::chrono::duration<double>(Clock::now()-t).count();
        output_seconds += seconds;
        std::cout << "VTK " << frame+1 << "/" << frames << " | step " << completed
                  << " | time " << double(completed)*double(input.dt)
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
