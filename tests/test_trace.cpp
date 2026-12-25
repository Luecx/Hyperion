#include "core/smoothing_kernel.hpp"
#include "io/trace_csv.hpp"
#include "core/density.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace sph;

int main() try {
    TraceRecord r{};
    r.step=5;
    r.particle=42;
    r.correction_failed=true;
    r.gradient.a[0][0]=2;
    r.density_before=1;
    r.density_after=Real(0.5);
    r.density_sum=Real(0.75);
    r.density_self=Real(0.125);
    if (density_contribution({0,0,0},2,1)!=2*smoothing_kernel(0,1)
        || density_contribution({2,0,0},2,1)!=0
        || density_contribution({Real(2.1),0,0},2,1)!=0
        || density_contribution({1,0,0},2,1)!=2*smoothing_kernel(1,1))
        throw std::runtime_error("incorrect density kernel support or self contribution");
    std::ostringstream header, row;
    trace_csv_header(header);
    trace_csv_row(row,r,Real(0.25));
    std::string h=header.str(), s=row.str();
    if (std::count(h.begin(),h.end(),',') != std::count(s.begin(),s.end(),','))
        throw std::runtime_error("trace header and row size differ");
    if (s.find("5,1.25,42,")!=0 || h.find("raw_L_22\n")==std::string::npos ||
        h.find("density_before,density_after,density_sum,density_self") == std::string::npos ||
        s.find(",1,0.5,0.75,0.125,")==std::string::npos)
        throw std::runtime_error("incorrect trace formatting");
    std::cout << "PASS: trace CSV\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
