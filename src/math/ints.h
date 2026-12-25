#pragma once

#include <stdint.h>

namespace sph{

using Index  = uint32_t;
using Key    = uint64_t;
using Offset = uint64_t;
using Byte   = unsigned char;

constexpr Key invalid_key = ~Key(0);

}


