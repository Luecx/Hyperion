#pragma once

#include "core/trace.hpp"
#include <iomanip>
#include <ostream>

namespace sph {

inline void trace_csv_header(std::ostream& out) {
    out << "step,time,particle_id,material_id,sorted_index,buffered_neighbors,active_neighbors,"
           "correction_enabled,correction_fallback,error_flags,x,y,z,vx,vy,vz,"
           "density_before,density_after,density_sum,density_self,energy_before,energy_after,"
           "plastic_strain_before,plastic_strain_after,damage_before,damage_after,spalled_before,spalled_after,"
           "trace_L,trace_raw_L,dt_trace_L,";
    for (const char* name : {"stress_before","stress_after","moment","correction"})
        for (const char* component : {"xx","yy","zz","xy","xz","yz"})
            out << name << '_' << component << ',';
    for (const char* name : {"L","raw_L"})
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
            out << name << '_' << i << j;
            if (name[0]!='r' || i!=2 || j!=2) out << ',';
        }
    out << '\n';
}

inline void trace_csv_row(std::ostream& out, const TraceRecord& r, Real dt) {
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << r.step << ',' << double(r.step)*double(dt) << ',' << r.particle << ',' << r.material
        << ',' << r.sorted_index << ',' << r.buffered_neighbors << ',' << r.active_neighbors
        << ',' << int(r.correction_enabled) << ',' << int(r.correction_fallback) << ',' << r.error_flags
        << ',' << r.x.x << ',' << r.x.y << ',' << r.x.z << ',' << r.v.x << ',' << r.v.y << ',' << r.v.z
        << ',' << r.density_before << ',' << r.density_after << ',' << r.density_sum << ',' << r.density_self
        << ',' << r.energy_before << ',' << r.energy_after
        << ',' << r.history_before.plastic_strain << ',' << r.history_after.plastic_strain
        << ',' << r.history_before.damage << ',' << r.history_after.damage
        << ',' << int(r.history_before.spalled) << ',' << int(r.history_after.spalled)
        << ',' << trace(r.gradient) << ',' << trace(r.raw_gradient) << ',' << dt*trace(r.gradient);
    for (auto s : {r.stress_before,r.stress_after,r.moment,r.correction})
        out << ',' << s.xx << ',' << s.yy << ',' << s.zz << ',' << s.xy << ',' << s.xz << ',' << s.yz;
    for (auto m : {r.gradient,r.raw_gradient})
        for(int i=0;i<3;++i) for(int j=0;j<3;++j) out << ',' << m.a[i][j];
    out << '\n';
}

} // namespace sph
