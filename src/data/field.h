#pragma once
#include <stddef.h>
#include <stdexcept>
#include <utility>
#include "core/cuda.h"
#include "core/function.h"

namespace sph {

// Array with a CPU and a GPU side. Memory is allocated on first use, so data
// that stays on the GPU costs no CPU memory. The two sides are independent
// until one of the sync functions is called.
//
// A field can be passed to a kernel by value. The copy only holds the pointers
// and never frees them, so the original must outlive every copy.
template<class T>
class Field {
public:
    explicit Field(size_t size = 0) : size_(size), capacity_(size) {}

    // Copy for kernels: same pointers, but no ownership
    SPH_HD Field(const Field& other)
        : size_(other.size_), capacity_(other.capacity_), cpu_(other.cpu_), gpu_(other.gpu_), owner_(false) {}

    Field& operator=(const Field&) = delete;

    // Only the original frees the memory. Kernels never do.
    SPH_HD ~Field() {
#ifndef __CUDA_ARCH__
        if (owner_) free();
#endif
    }

    SPH_HD size_t size() const { return size_; }

    // Pointer to each side, null if that side is not allocated
    SPH_HD T*       cpu()       { return cpu_; }
    SPH_HD const T* cpu() const { return cpu_; }
    SPH_HD T*       gpu()       { return gpu_; }
    SPH_HD const T* gpu() const { return gpu_; }

    // Allocates one side. Does nothing if it already exists.
    // CPU entries start at zero, GPU entries are uninitialized.
    void malloc_cpu() { if (!cpu_ && capacity_) cpu_ = new T[capacity_]{}; }
    void malloc_gpu() { if (!gpu_ && capacity_) SPH_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_), capacity_ * sizeof(T))); }

    // Changes the size, the old contents are lost. If the memory is large enough it
    // is kept. Otherwise both sides are freed and have to be allocated again.
    // One eighth is added on top, so that a slowly growing field is not
    // reallocated every time.
    void resize_discard(size_t size) {
        if (!owner_) throw std::logic_error("resize_discard: field is only a copy");
        if (size > capacity_) {
            free();
            cpu_      = nullptr;
            gpu_      = nullptr;
            capacity_ = size + size / 8;
        }
        size_ = size;
    }

    // Copies GPU -> CPU
    void sync_cpu() {
        if (!size_) return;
        if (!gpu_) throw std::logic_error("sync_cpu: field has no GPU data");
        malloc_cpu();
        SPH_CUDA(cudaMemcpy(cpu_, gpu_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
    }

    // Copies CPU -> GPU
    void sync_gpu() {
        if (!size_) return;
        if (!cpu_) throw std::logic_error("sync_gpu: field has no CPU data");
        malloc_gpu();
        SPH_CUDA(cudaMemcpy(gpu_, cpu_, size_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    // Exchanges the contents of two fields without copying any entries
    void swap(Field& other) noexcept {
        std::swap(size_,     other.size_);
        std::swap(capacity_, other.capacity_);
        std::swap(cpu_,      other.cpu_);
        std::swap(gpu_,      other.gpu_);
        std::swap(owner_,    other.owner_);
    }

private:
    size_t size_     = 0;  // number of entries in use
    size_t capacity_ = 0;  // number of entries that are allocated
    T*     cpu_      = nullptr;
    T*     gpu_      = nullptr;
    bool   owner_    = true;

    void free() {
        delete[] cpu_;
        if (gpu_) cudaFree(gpu_);
    }
};

} // namespace sph