#include "io/vtk_binary.h"
#include "materials/history.h"
#include "math/ints.h"
#include <sstream>
#include <vector>
#include <iostream>

using namespace sph;

struct ParticleOutput {
    Vec3 x, v;
    Real mass, rho, energy;
    Sym3 stress;
    Index id, material;
    History history;
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    std::ostringstream stream(std::ios::binary);
    ParticleOutput p{{1,2,3},{-1,0,2},4,5,6,{1,2,3,4,5,6},0x01020304,7,{}};
    write_vtk_binary(stream, std::vector<ParticleOutput>{p}, {{"porosity",{Real(0.5)}}});
    const std::string data = stream.str();
    size_t pos = 0;
    auto header = [&](const std::string& str) {
        require(data.compare(pos,str.size(),str)==0,"incorrect VTK header or block boundary");
        pos += str.size();
    };
    auto u32 = [&](uint32_t x) {
        for (int i=3;i>=0;--i) {
            require(pos<data.size() && uint8_t(data[pos])==uint8_t(x>>(8*i)), "incorrect 32-bit payload");
            ++pos;
        }
    };
    auto real = [&](Real x) {
        if constexpr(sizeof(Real)==4) {
            uint32_t bits; std::memcpy(&bits,&x,4); u32(bits);
        } else {
            uint64_t bits; std::memcpy(&bits,&x,8);
            u32(uint32_t(bits>>32)); u32(uint32_t(bits));
        }
    };
    const std::string t = sizeof(Real)==4 ? "float" : "double";
    header("# vtk DataFile Version 3.0\nHyperion\nBINARY\nDATASET POLYDATA\nPOINTS 1 "+t+"\n");
    real(1); real(2); real(3);
    header("\nVERTICES 1 2\n"); u32(1); u32(0);
    header("\nPOINT_DATA 1\nVECTORS velocity "+t+"\n"); real(-1); real(0); real(2);
    auto scalar_header = [&](const std::string& name, const std::string& type) {
        header("\nSCALARS "+name+" "+type+" 1\nLOOKUP_TABLE default\n");
    };
    scalar_header("density",t); real(5);
    scalar_header("mass",t); real(4);
    scalar_header("internal_energy",t); real(6);
    scalar_header("particle_id","unsigned_int"); u32(0x01020304);
    scalar_header("material_id","unsigned_int"); u32(7);
    scalar_header("plastic_strain",t); real(0);
    scalar_header("damage",t); real(0);
    scalar_header("spalled","int"); u32(0);
    scalar_header("porosity",t); real(Real(0.5));
    header("\nTENSORS stress "+t+"\n");
    for (Real x : {1,4,5,4,2,6,5,6,3}) real(x);
    header("\n"); require(pos==data.size(),"unexpected trailing data");

    std::ostringstream large;
    VtkBinaryWriter writer(large);
    for (uint32_t i=0;i<20000;++i) writer.scalar(i);
    writer.end_block();
    require(large.str().size()==80001,"buffer flush lost data");
    auto bytes=large.str();
    for (uint32_t i=0;i<20000;++i)
        for (int j=0;j<4;++j)
            require(uint8_t(bytes[4*i+j])==uint8_t(i>>(8*(3-j))),"buffer payload mismatch");
    std::cout << "PASS: binary VTK headers, fields, byte order, buffer boundaries\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
