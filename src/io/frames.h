#pragma once

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sph {

// Frame count includes both endpoints for a series. A single frame is final.
inline int frame_step(int steps, int frames, int frame) {
    if (steps < 1 || frames < 1 || int64_t(frames) > int64_t(steps)+1 ||
        frame < 0 || frame >= frames)
        throw std::invalid_argument("invalid frame count or frame index");
    if (frames == 1) return steps;
    return int(int64_t(frame)*steps/(frames-1));
}

inline std::string frame_path(const std::string& path, int steps, int frames, int frame) {
    const int step=frame_step(steps,frames,frame);
    if (frames==1) return path;
    std::string prefix=path;
    if (prefix.size()>=4 && prefix.substr(prefix.size()-4)==".vtk")
        prefix.resize(prefix.size()-4);
    std::ostringstream name;
    name << prefix << '_' << std::setfill('0')
         << std::setw(std::max(6,int(std::to_string(steps).size()))) << step << ".vtk";
    return name.str();
}

} // namespace sph
