#include "io/frames.hpp"
#include <iostream>
#include <limits>

using namespace sph;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    require(frame_step(100,1,0)==100,"single frame is not final");
    require(frame_path("result.vtk",100,1,0)=="result.vtk","single filename changed");
    require(frame_step(1000,11,0)==0 && frame_step(1000,11,10)==1000,"missing endpoints");
    require(frame_path("result.vtk",1000,11,10)=="result_001000.vtk","wrong filename");
    require(frame_path("dir.with.dot/result",10,4,0)=="dir.with.dot/result_000000.vtk","wrong prefix");
    for (int steps=1; steps<100; ++steps) {
        for (int frames=2; frames<=steps+1; ++frames) {
            require(frame_step(steps,frames,0)==0,"missing initial frame");
            int prev=0;
            for (int i=1;i<frames;++i) {
                int next=frame_step(steps,frames,i);
                require(next>prev,"duplicate frame");
                int spacing=next-prev;
                require(spacing==steps/(frames-1) || spacing==steps/(frames-1)+1,"uneven sampling");
                prev=next;
            }
            require(prev==steps,"missing final frame");
        }
    }
    int big=std::numeric_limits<int>::max();
    require(frame_step(big,big,big-1)==big,"integer overflow");
    bool rejected=false;
    try { frame_step(5,7,0); } catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"too many frames accepted");
    std::cout << "PASS: VTK frame scheduling, filenames, bounds\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
