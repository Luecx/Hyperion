#include "cli/argparse.h"
#include "cli/config.h"
#include <initializer_list>
#include <iostream>
#include <sstream>

using namespace sph;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Reads the arguments into a new config
Config read(std::vector<const char*> arguments) {
    arguments.insert(arguments.begin(), "hyperion");
    Config result;
    require(read_arguments(int(arguments.size()), arguments.data(), result), "unexpected help");
    return result;
}

// The arguments must be rejected with a message that contains text
void rejects(const std::vector<const char*>& arguments, const std::string& text) {
    std::string message;
    try { read(arguments); }
    catch (const std::invalid_argument& e) { message = e.what(); }
    require(message.find(text) != std::string::npos, "not rejected with '" + text + "', but '" + message + "'");
}

int main() try {
    const Config defaults = read({"in.k"});
    require(defaults.input == "in.k" && defaults.steps == 100 && defaults.h == 0 && defaults.dt == 0, "defaults");
    require(defaults.frames == 0 && defaults.output.empty(), "output must be off by default");
    require(defaults.viscosity.alpha == 1 && defaults.viscosity.beta == 2, "default viscosity");
    require(defaults.reuse && defaults.renormalize && defaults.skin == Real(0.1) &&
            defaults.check_every == 64 && defaults.log_every == 100, "default solver settings");

    // Options may stand before and after the input file
    const Config all = read({"--steps", "20", "--no-reuse", "in.k", "--h", "0.5", "--dt", "1e-3", "--alpha", "0",
                             "--beta", "3", "--output", "a.vtk", "--frames", "5", "--skin", "0.25",
                             "--check-every", "8", "--log-every", "0", "--no-renormalize"});
    require(all.input == "in.k" && all.steps == 20 && all.h == Real(0.5) && all.dt == Real(1e-3), "run options");
    require(all.viscosity.alpha == 0 && all.viscosity.beta == 3, "viscosity options");
    require(all.output == "a.vtk" && all.frames == 5, "output options");
    require(!all.reuse && !all.renormalize && all.skin == Real(0.25) && all.check_every == 8 && all.log_every == 0,
            "solver options");

    // One of --output and --frames is enough
    require(read({"in.k", "--output", "a.vtk"}).frames == 1, "one frame by default");
    require(read({"in.k", "--frames", "3"}).output == "output.vtk", "default file name");

    // Both ends of a range are allowed
    require(read({"in.k", "--skin", "0.001"}).skin == min_skin && read({"in.k", "--skin", "1"}).skin == 1, "skin limits");
    require(read({"in.k", "--check-every", "1024"}).check_every == 1024, "check limit");

    rejects({},                                  "missing argument: input.k");
    rejects({"in.k", "other.k"},                 "unexpected argument: other.k");
    rejects({"in.k", "--step", "5"},             "unknown option: --step");
    rejects({"in.k", "--steps"},                 "missing value for --steps");
    rejects({"in.k", "--steps", "0"},            "invalid value for --steps: 0 (must be an integer at least 1)");
    rejects({"in.k", "--steps", "5.5"},          "invalid value for --steps");
    rejects({"in.k", "--steps", "5x"},           "invalid value for --steps");
    rejects({"in.k", "--steps", ""},             "invalid value for --steps");
    rejects({"in.k", "--steps", "--no-reuse"},   "invalid value for --steps");
    rejects({"in.k", "--steps", "4294967297"},   "invalid value for --steps");
    rejects({"in.k", "--log-every", "-1"},       "invalid value for --log-every");
    rejects({"in.k", "--check-every", "1025"},   "between 1 and 1024");
    rejects({"in.k", "--skin", "0"},             "between 0.001 and 1");
    rejects({"in.k", "--skin", "1.5"},           "invalid value for --skin");
    rejects({"in.k", "--h", "0"},                "greater than 0");
    rejects({"in.k", "--dt", "-1"},              "invalid value for --dt");
    rejects({"in.k", "--dt", "nan"},             "invalid value for --dt");
    rejects({"in.k", "--dt", "1e999"},           "invalid value for --dt");
    rejects({"in.k", "--alpha", "-0.1"},         "at least 0");
    rejects({"in.k", "--beta", "inf"},           "invalid value for --beta");
    rejects({"in.k", "--steps", "5", "--frames", "7"}, "invalid frame count");

    // The help lists every option, also if other arguments are wrong
    const char* arguments[] = {"hyperion", "--unknown", "--help"};
    std::ostringstream text;
    std::streambuf* console = std::cout.rdbuf(text.rdbuf());
    Config unused;
    const bool run = read_arguments(3, arguments, unused);
    std::cout.rdbuf(console);
    require(!run, "help must not start a run");
    for (const char* name : {"input.k", "--steps N", "--h H", "--dt DT", "--alpha A", "--beta B", "--output FILE",
                             "--frames N", "--skin S", "--check-every N", "--log-every N", "--no-reuse",
                             "--no-renormalize", "(default: 100)"})
        require(text.str().find(name) != std::string::npos, std::string("missing in help: ") + name);

    std::cout << "PASS: command line options, defaults, ranges, invalid input, help\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
