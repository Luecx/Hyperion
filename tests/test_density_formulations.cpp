#include "core/density.hpp"
#include "core/correction.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sph;

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Sample {
    Real sum{}, rate{};
    Sym3 moment{};    // without the 1/rho factor
    Mat3 numerator{}; // without the 1/rho factor
};

// Prescribed positions and velocities, not a time-marching material/force test.
// Evaluate one probe by brute force using the same kernel as Hyperion.
Sample evaluate_probe(const std::vector<Vec3>& x, const std::vector<Vec3>& v,
              size_t i, Real mass, Real h) {
    Sample s{};
    for(size_t j=0;j<x.size();++j) {
        const Vec3 d=x[i]-x[j];
        s.sum+=density_contribution(d,mass,h);
        if(i==j) continue;
        const Vec3 g=grad_kernel(d,h);
        add_moment(s.moment,d,g,mass);
        outer_add(s.numerator,v[j]-v[i],g,mass);
        s.rate+=mass*dot(v[i]-v[j],g);
    }
    return s;
}

Real corrected_rate(const Sample& s, Real rho, bool& corrected) {
    // Same operator, weighting, inversion and fallback as the current solver.
    Sym3 m{s.moment.xx/rho,s.moment.yy/rho,s.moment.zz/rho,
        s.moment.xy/rho,s.moment.xz/rho,s.moment.yz/rho};
    Mat3 L=s.numerator;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) L.a[i][j]/=rho;
    Sym3 B{};
    corrected=invert_moment(m,B);
    return -rho*trace(right_multiply_sym(L,B));
}

struct Evolution {
    Real rho_raw{}, rho_corrected{}, initial_sum{};
    int fallbacks{};
};

void report(const char* label, const Evolution& e, Real sum, Real ref, Real exact) {
    std::cout << std::left << std::setw(24) << label << std::right
              << std::setw(14) << e.rho_raw
              << std::setw(14) << e.rho_corrected
              << std::setw(14) << sum
              << std::setw(14) << reference_density_sum(ref,e.initial_sum,sum);
    if(exact>0) std::cout << std::setw(14) << exact;
    else std::cout << std::setw(14) << "-";
    std::cout << std::setw(12) << e.fallbacks << '\n';
}

// Compression followed by an exact reversal of the prescribed positions.
// Center, face and corner have identical analytic material density.
void affine_case() {
    const Real h=Real(1.3), mass=1, ref=1;
    constexpr int n=9, steps=1000;
    std::vector<Vec3> X;
    for(int k=0;k<n;++k) for(int j=0;j<n;++j) for(int i=0;i<n;++i)
        X.push_back({Real(i),Real(j),Real(k)});
    std::vector<Vec3> x=X, v(X.size());
    size_t probes[]={size_t(4+n*4+n*n*4),size_t(n*4+n*n*4),0};
    const char* names[]={"center","face","corner"};
    Evolution e[3];
    for(int p=0;p<3;++p) {
        e[p]={ref,ref,evaluate_probe(x,v,probes[p],mass,h).sum,0};
        require(std::abs(reference_density_sum(ref,e[p].initial_sum,e[p].initial_sum)-ref)<Real(1e-6),
            "normalized density not exact initially");
    }
    const Real dt=Real(1)/steps;
    for(int step=0;step<2*steps;++step) {
        const bool loading=step<steps;
        const Real a=loading?Real(1)-Real(0.2)*Real(step)/steps:
            Real(0.8)+Real(0.2)*Real(step-steps)/steps;
        const Real adot=loading?Real(-0.2):Real(0.2);
        for(size_t i=0;i<X.size();++i) { x[i]=X[i]*a;v[i]=X[i]*adot; }
        for(int p=0;p<3;++p) {
            const Sample s=evaluate_probe(x,v,probes[p],mass,h);
            e[p].rho_raw+=dt*s.rate;
            bool corrected=false;
            e[p].rho_corrected+=dt*corrected_rate(s,e[p].rho_corrected,corrected);
            if(!corrected) ++e[p].fallbacks;
        }
        if(step+1==steps || step+1==2*steps) {
            const Real end_a=step+1==steps?Real(0.8):Real(1);
            for(size_t i=0;i<X.size();++i) x[i]=X[i]*end_a;
            for(int p=0;p<3;++p) {
                const Sample end=evaluate_probe(x,v,probes[p],mass,h);
                const Real exact=ref/(end_a*end_a*end_a);
                std::string label=std::string(names[p])+(step+1==steps?" compressed":" returned");
                report(label.c_str(),e[p],end.sum,ref,exact);
                require(e[p].rho_raw>0 && e[p].rho_corrected>0,"invalid affine density");
                require(e[p].fallbacks==0 && std::abs(e[p].rho_corrected-exact)<Real(1e-3),
                    "full-rank corrected affine density deviates from analytic value");
                require(std::abs(e[p].rho_raw-(ref+end.sum-e[p].initial_sum))<Real(2e-3),
                    "raw continuity rate inconsistent with summed density increment");
                if(step+1==2*steps)
                    require(std::abs(reference_density_sum(ref,e[p].initial_sum,end.sum)-ref)<Real(1e-6),
                        "position-based density failed reversible path");
            }
        }
    }
}

// One pair is moved apart and then back, through the kernel support boundary.
void separation_case() {
    const Real h=1, mass=1, ref=1;
    constexpr int steps=1000;
    std::vector<Vec3> x={{0,0,0},{Real(0.5),0,0}},v(2);
    Evolution e{ref,ref,evaluate_probe(x,v,0,mass,h).sum,0};
    const Real dt=Real(1)/steps;
    const Real self=mass*kernel(0,h);
    for(int step=0;step<2*steps;++step) {
        const bool outward=step<steps;
        const Real a=outward?Real(0.5)+Real(2.5)*Real(step)/steps:
            Real(3)-Real(2.5)*Real(step-steps)/steps;
        x[1].x=a;
        v[1].x=outward?Real(2.5):Real(-2.5);
        const auto s=evaluate_probe(x,v,0,mass,h);
        const Real rho=reference_density_sum(ref,e.initial_sum,s.sum);
        require(rho>0,"position-based density lost positivity");
        require(s.sum>=self,"self contribution lost");
        e.rho_raw+=dt*s.rate;
        bool corrected=false;
        e.rho_corrected+=dt*corrected_rate(s,e.rho_corrected,corrected);
        if(!corrected) ++e.fallbacks;
        if(step+1==steps || step+1==2*steps) {
            x[1].x=outward?Real(3):Real(0.5);
            const auto end=evaluate_probe(x,v,0,mass,h);
            report(outward?"pair separated":"pair returned",e,end.sum,ref,-1);
            require(e.fallbacks==step+1,"rank-deficient pair unexpectedly inverted");
            require(std::abs(e.rho_raw-(ref+end.sum-e.initial_sum))<Real(2e-3),
                "raw pair continuity rate inconsistent with summed density increment");
            if(outward) require(end.sum==self,"isolated pair density not self term");
            else require(std::abs(reference_density_sum(ref,e.initial_sum,end.sum)-ref)<Real(1e-6),
                "position-based pair density failed reversible path");
        }
    }
}

// Verify the analytic derivative of the reference-normalized sum at a generic
// point and rigid translation invariance (no history or support switch).
void functional_test() {
    const Real h=1, ref=Real(1.7), mass=Real(0.8);
    std::vector<Vec3> x={{Real(0.1),0,0},{Real(0.7),Real(0.3),0},{Real(-0.2),0,Real(0.4)}};
    std::vector<Vec3> v={{Real(0.2),Real(0.1),0},{Real(-0.5),0,0},{0,Real(0.25),Real(0.1)}};
    const Real s0=evaluate_probe(x,v,0,mass,h).sum;
    const Sample s=evaluate_probe(x,v,0,mass,h);
    const Real analytic=ref/s0*s.rate;
    const Real eps=sizeof(Real)==sizeof(float)?Real(1e-3):Real(1e-5);
    auto plus=x, minus=x, translated=x;
    for(size_t i=0;i<x.size();++i) {
        plus[i]=x[i]+v[i]*eps; minus[i]=x[i]-v[i]*eps;
        translated[i]=x[i]+Vec3{1,2,-1};
    }
    Real fd=(reference_density_sum(ref,s0,evaluate_probe(plus,v,0,mass,h).sum)-
        reference_density_sum(ref,s0,evaluate_probe(minus,v,0,mass,h).sum))/(2*eps);
    require(std::abs(fd-analytic)<Real(5e-4),"functional density derivative mismatch");
    require(std::abs(reference_density_sum(ref,s0,evaluate_probe(translated,v,0,mass,h).sum)-ref)<Real(2e-6),
        "functional density under rigid translation");
}

} // namespace

int main() try {
    std::cout << std::setprecision(7)
        << std::left << std::setw(24) << "case" << std::right
        << std::setw(14) << "rho_raw" << std::setw(14) << "rho_corrected"
        << std::setw(14) << "rho_sum" << std::setw(14) << "rho_function"
        << std::setw(14) << "exact" << std::setw(12) << "fallbacks" << '\n';
    functional_test();
    affine_case();
    separation_case();
    std::cout << "PASS: prescribed SPH density operators and functional density invariants\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
