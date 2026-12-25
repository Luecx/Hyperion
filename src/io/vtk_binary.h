#pragma once
#include "math/real.h"
#include "math/sym3.h"
#include "math/vec3.h"
#include <array>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

namespace sph {

// Legacy VTK stores binary payloads in big-endian byte order.
class VtkBinaryWriter {
    std::ostream& out_;
    std::array<char, 65536> buffer_;
    size_t used_ = 0;
    const uint16_t endian_probe_ = 1;
    const bool little_ = *reinterpret_cast<const unsigned char*>(&endian_probe_) == 1;

    void flush() {
        out_.write(buffer_.data(), used_);
        used_ = 0;
    }
public:
    explicit VtkBinaryWriter(std::ostream& out) : out_(out) {}

    template<class T> void scalar(T value) {
        static_assert(std::is_arithmetic_v<T>);
        if (used_ + sizeof(T) > buffer_.size()) flush();
        char bytes[sizeof(T)];
        std::memcpy(bytes, &value, sizeof(T));
        for (size_t i = 0; i < sizeof(T); ++i)
            buffer_[used_++] = bytes[little_ ? sizeof(T)-1-i : i];
    }
    void end_block() { flush(); out_.put('\n'); }
};


using VtkScalars = std::vector<std::pair<std::string, std::vector<Real>>>;

// Separate formatting from GPU downloads so the exact file layout is CPU-testable.
template<class Particles>
void write_vtk_binary(std::ostream& out, const Particles& particles, const VtkScalars& extra = {}) {
    if (particles.size() > size_t(INT32_MAX)/2)
        throw std::length_error("legacy VTK connectivity exceeds 32-bit limit");
    VtkBinaryWriter binary(out);
    const char* type = sizeof(Real) == sizeof(double) ? "double" : "float";
    out << "# vtk DataFile Version 3.0\nHyperion\nBINARY\nDATASET POLYDATA\nPOINTS "
        << particles.size() << ' ' << type << '\n';
    for (const auto& p : particles) {
        binary.scalar(p.x.x()); binary.scalar(p.x.y()); binary.scalar(p.x.z());
    }
    binary.end_block();
    out << "VERTICES " << particles.size() << ' ' << 2*particles.size() << '\n';
    for (size_t i = 0; i < particles.size(); ++i) {
        binary.scalar(int32_t(1)); binary.scalar(int32_t(i));
    }
    binary.end_block();
    out << "POINT_DATA " << particles.size() << '\n';
    out << "VECTORS velocity " << type << '\n';
    for (const auto& p : particles) {
        binary.scalar(p.v.x()); binary.scalar(p.v.y()); binary.scalar(p.v.z());
    }
    binary.end_block();
    auto scalar = [&](const char* name, const char* t, auto fn) {
        out << "SCALARS " << name << ' ' << t << " 1\nLOOKUP_TABLE default\n";
        for (const auto& p : particles) binary.scalar(fn(p));
        binary.end_block();
    };
    scalar("density", type, [](const auto& p){return p.rho;});
    scalar("mass", type, [](const auto& p){return p.mass;});
    scalar("internal_energy", type, [](const auto& p){return p.energy;});
    scalar("particle_id", "unsigned_int", [](const auto& p){return p.id;});
    scalar("material_id", "unsigned_int", [](const auto& p){return p.material;});
    scalar("plastic_strain", type, [](const auto& p){return p.history.plastic_strain;});
    scalar("damage", type, [](const auto& p){return p.history.damage;});
    scalar("spalled", "int", [](const auto& p){return int32_t(p.history.spalled);});
    for (const auto& [name, values] : extra) {
        if (values.size() != particles.size()) throw std::invalid_argument("VTK scalar size mismatch");
        out << "SCALARS " << name << ' ' << type << " 1\nLOOKUP_TABLE default\n";
        for (Real value : values) binary.scalar(value);
        binary.end_block();
    }
    out << "TENSORS stress " << type << '\n';
    for (const auto& p : particles)
        for (int i=0; i<3; ++i)
            for (int j=0; j<3; ++j) binary.scalar(p.stress(i,j));
    binary.end_block();
    if (!out) throw std::runtime_error("failed writing VTK");
}

} // namespace sph
