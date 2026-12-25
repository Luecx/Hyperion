#include "io/keyword.h"
#include "materials/gruneisen.h"
#include "materials/johnson_cook_damage.h"
#include "materials/spall.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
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
            << "*INITIAL_VELOCITY_NODE\n";
        // Full fixed-width card, defined before the nodes.
        for(int v : {42,1,-2,3,0,0,0,0}) out << std::setw(10) << v;
        out << "\n"
            << "*NODE\n42,0,0,0\n43 1 0 0\n"
            << "*END\n";
    }

    auto input = read_keyword(path);
    require(input.model.particles().size() == 2, "wrong particle count");
    require(input.model.materials().size() == 1, "wrong material count");
    require(input.model.materials()[0].density() == 2, "wrong density");
    require(input.model.materials()[0].find<LinearEos>() && input.model.materials()[0].find<LinearElastic>(),
        "elastic card must provide EOS and strength");
    require(input.model.particles()[1].position.x() == 1, "wrong position");
    require(input.model.particles()[1].mass == 2, "wrong mass");
    auto v0=input.model.particles()[0].velocity;
    auto v1=input.model.particles()[1].velocity;
    require(v0.x()==1 && v0.y()==-2 && v0.z()==3, "wrong initial velocity");
    require(v1.x()==0 && v1.y()==0 && v1.z()==0, "unspecified node must start at rest");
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
            << "*NODE\n42,0,0,0\n"
            << "*INITIAL_VELOCITY_NODE\n42,4,0,-1\n*END\n";
    }
    auto plastic = read_keyword(path);
    require(plastic.model.materials().size()==1,"wrong JC material count");
    const auto& m=plastic.model.materials()[0];
    const auto* strength=m.find<JohnsonCook>();
    const auto* damage=m.find<JohnsonCookDamage>();
    const auto* spall=m.find<SpallCutoff>();
    const auto* eos=m.find<Gruneisen>();
    require(strength && damage && spall && eos && m.model_count()==4,"wrong JC model set");
    require(m.density()==2 && strength->shear==10 && strength->n==Real(0.5) && strength->thermal.melt_temperature==1000 &&
        strength->thermal.heat_capacity==2 && spall->tensile_pressure==-3,"wrong JC parameters");
    require(damage->D1==Real(2.5) && damage->minimum_fracture_strain==Real(1e-6) &&
        damage->reference_rate==1 && damage->thermal.melt_temperature==1000,"wrong damage parameters");
    require(eos->c==2 && eos->gamma0==Real(1.5),"wrong EOS association");
    require(plastic.model.particles()[0].velocity.x()==4 &&
        plastic.model.particles()[0].velocity.z()==-1,"wrong comma-separated velocity");

    // Reject unsupported rotations/local coordinates, dangling and duplicate IDs.
    for(const char* record : {"42,1,2,3,1,0,0,0", "42,1,2,3,0,0,0,2",
                              "999,1,2,3", "42,1,2,3\n42,4,5,6"}) {
        {
            std::ofstream out(path);
            out << "*PART\nSolid\n1,1,7\n*MAT_ELASTIC\n7,2,100,0.3\n"
                << "*ELEMENT_SPH\n42,1,2\n*NODE\n42,0,0,0\n"
                << "*INITIAL_VELOCITY_NODE\n" << record << "\n*END\n";
        }
        bool rejected=false;
        try { read_keyword(path); } catch(const std::exception&) { rejected=true; }
        require(rejected,"invalid velocity accepted");
    }

    // Constraints: fixed-width, comma-separated and short cards, two cards for one node
    const std::string block =
        "*PART\nSolid\n1,1,7\n*MAT_ELASTIC\n7,2,100,0.3\n"
        "*ELEMENT_SPH\n42,1,2\n43,1,2\n44,1,2\n45,1,2\n"
        "*NODE\n42,0,0,0\n43,1,0,0\n44,2,0,0\n45,3,0,0\n46,4,0,0\n";
    {
        std::ofstream out(path);
        out << block << "*BOUNDARY_SPC_NODE\n";
        for(int v : {42,0,1,1,1,1,1,1}) out << std::setw(10) << v;
        out << "\n" << std::setw(10) << 43 << std::setw(20) << 1 << "\n" // blank CID, nothing after DOFX
            << "44,0,1,0,0,0,0,0\n44,0,0,0,1,0,0,0\n"
            << "*INITIAL_VELOCITY_NODE\n43,4,5,6\n*END\n";
    }
    const auto constrained = read_keyword(path);
    const auto locked = [&](size_t i, bool x, bool y, bool z) {
        const Vec3 v = constrained.model.particles()[i].prescribed_velocity;
        const bool expected[3] = {x,y,z};
        for(int k=0;k<3;++k) if(expected[k] ? v[k]!=0 : v[k]==v[k]) return false;
        return true;
    };
    require(locked(0,true,true,true),"wrong clamped node");
    require(locked(1,true,false,false),"wrong short constraint card");
    require(locked(2,true,false,true),"two constraint cards do not add up");
    require(locked(3,false,false,false),"node without a card is constrained");

    // Reject local coordinates, unknown values and nodes, and other variants
    for(const char* cards : {"*BOUNDARY_SPC_NODE\n42,3,1,1,1,0,0,0", "*BOUNDARY_SPC_NODE\n42,0,2,0,0,0,0,0",
                             "*BOUNDARY_SPC_NODE\n999,0,1,1,1,0,0,0", "*BOUNDARY_SPC_NODE\n46,0,1,1,1,0,0,0",
                             "*BOUNDARY_SPC_NODE\n42", "*BOUNDARY_SPC_SET\n1,0,1,1,1,0,0,0",
                             "*BOUNDARY_SPC_NODE_BIRTH_DEATH\n42,0,1,1,1,0,0,0\n0,1"}) {
        {
            std::ofstream out(path);
            out << block << cards << "\n*END\n";
        }
        bool rejected=false;
        try { read_keyword(path); } catch(const std::exception&) { rejected=true; }
        require(rejected,"invalid constraint accepted");
    }

    {
        std::ofstream out(path);
        out << "*ELEMENT_SPH\n42,1,2\n*END\n";
    }
    bool rejected = false;
    try { read_keyword(path); } catch (const std::exception&) { rejected = true; }
    require(rejected, "missing references were accepted");

    std::cout << "PASS: keyword geometry, mass, density, h/dt, Johnson-Cook/EOS, initial velocities, constraints, missing references\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
