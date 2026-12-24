#include "io/keyword.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv) try {
    using namespace sph;
    using Clock = std::chrono::steady_clock;

    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: hyperion input.k [--steps N] [--h H] [--dt DT] [--output FILE.vtk]\n";
        return argc < 2 ? 1 : 0;
    }

    const std::string path = argv[1];
    int steps = 100;
    Real h = 0, dt = 0;
    std::string output;

    for (int i = 2; i < argc; ++i) {
        std::string option = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
        std::string value = argv[++i];
        size_t end = 0;
        if (option == "--steps") {
            steps = std::stoi(value, &end);
            if (end != value.size() || steps <= 0) throw std::invalid_argument("invalid step count");
        } else if (option == "--h" || option == "--dt") {
            Real v = Real(std::stod(value, &end));
            if (end != value.size() || !finite(v) || v <= 0)
                throw std::invalid_argument("invalid value for " + option);
            if (option == "--h") h = v;
            else dt = v;
        } else if (option == "--output") {
            output = value;
        } else {
            throw std::invalid_argument("unknown option: " + option);
        }
    }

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
              << " | Steps: " << steps << '\n'
              << "Read [s]: " << std::chrono::duration<double>(loaded-start).count() << std::endl;

    Solver solver(input.model, {input.h, input.dt});
    auto initialized = Clock::now();
    solver.run(steps);
    auto finished = Clock::now();

    double seconds = std::chrono::duration<double>(finished-initialized).count();
    std::cout << "GPU initialization [s]: " << std::chrono::duration<double>(initialized-loaded).count()
              << "\nStepping [s]: " << seconds
              << "\nMean step [ms]: " << seconds*1000/steps << '\n';

    if (!output.empty()) solver.write_vtk(output);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
