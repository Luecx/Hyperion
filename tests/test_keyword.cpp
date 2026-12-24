#include "io/keyword.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cmath>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    const char* path = "test_keyword_input.k";
    struct Cleanup {
        const char* path;
        ~Cleanup() { std::remove(path); }
    } cleanup{path};

    {
        std::ofstream out(path);
        out << "*KEYWORD\n"
            << "*PART\nExample\n1,1,7\n"
            << "*MAT_ELASTIC_TITLE\nTest material\n7,2,100,0.3\n"
            << "*CONTROL_TIMESTEP\n0.002,0.5\n"
            << "*ELEMENT_SPH\n42,1,2,0\n43 1 2 0\n"
            << "*NODE\n42,0,0,0\n43 1 0 0\n"
            << "*END\n";
    }

    auto input = read_keyword(path);
    require(input.model.particles().size() == 2, "wrong particle count");
    require(input.model.materials().size() == 1, "wrong material count");
    require(input.model.materials()[0].density == 2, "wrong density");
    require(input.model.particles()[1].position.x == 1, "wrong position");
    require(input.model.particles()[1].mass == 2, "wrong mass");
    require(std::abs(input.h - Real(1.3)) < Real(1e-6), "wrong smoothing length");
    require(std::abs(input.dt - Real(0.002)) < Real(1e-7), "wrong time step");

    auto overridden = read_keyword(path, Real(0.5), Real(0.01));
    require(overridden.h == Real(0.5) && overridden.dt == Real(0.01), "overrides ignored");

    {
        std::ofstream out(path);
        out << "*KEYWORD\n"
            << "*PART\nSolid\n1,1,7,9\n"
            << "*MAT_JOHNSON_COOK_TITLE\nExample\n"
            << "7,2,10,0,0,0,1,0\n"
            << "1,2,0.5,0.02,1,1000,300,1\n"
            << "2,-3,3,1,2.5,0,0,0\n"
            << "0,0,1,0,0,0,0,0\n"
            << "*EOS_GRUNEISEN_TITLE\nExample EOS\n"
            << "9,2,1.2,0,0,1.5,0.2,0\n"
            << "1,0,0\n"
            << "*ELEMENT_SPH\n42,1,2\n"
            << "*NODE\n42,0,0,0\n*END\n";
    }
    auto plastic = read_keyword(path);
    require(plastic.model.materials().size()==1,"wrong JC material count");
    const auto& m=plastic.model.materials()[0];
    require(m.plastic && m.density==2 && m.strength.shear==10 &&
        m.strength.D1==Real(2.5) && m.strength.minimum_fracture_strain==Real(1e-6),
        "wrong JC parameters");
    require(m.eos.c==2 && m.eos.gamma0==Real(1.5),"wrong EOS association");

    {
        std::ofstream out(path);
        out << "*ELEMENT_SPH\n42,1,2\n*END\n";
    }
    bool rejected = false;
    try { read_keyword(path); } catch (const std::exception&) { rejected = true; }
    require(rejected, "missing references were accepted");

    std::cout << "PASS: keyword geometry, mass, density, h/dt, Johnson-Cook/EOS, missing references\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
