#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace sph {

// Throws an exception if a CUDA call failed. The message contains the call
// itself and the error description from CUDA.
inline void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

// Wraps a CUDA call and checks its result, for example
// SPH_CUDA(cudaMalloc(&pointer, bytes));
#define SPH_CUDA(...) ::sph::cuda_check((__VA_ARGS__), #__VA_ARGS__)

// Number of blocks needed to give each of n elements its own thread, for the given
// number of threads per block. Each launch chooses this number itself. Measured
// on the GPU, 32 is much faster than 256 for kernels that loop over the neighbor list.
inline int blocks(int n, int threads) { return n / threads + (n % threads != 0); }

#ifdef __CUDACC__
// Index of the current thread in a one-dimensional kernel launch
__device__ inline int thread_index() { return int(blockIdx.x) * blockDim.x + threadIdx.x; }
#endif

} // namespace sph
