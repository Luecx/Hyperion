#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <algorithm>

namespace sph {

inline void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

#define SPH_CUDA(...) ::sph::cuda_check((__VA_ARGS__), #__VA_ARGS__)

constexpr int threads = 256;
inline int blocks(int n) { return n / threads + (n % threads != 0); }

// Owns one contiguous GPU allocation. No solver or particle knowledge.
template<class T>
class Field {
    T* pointer_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;

    static constexpr size_t maximum_size = size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T);

    static T* allocate(size_t n) {
        if (n > maximum_size)
            throw std::length_error("field allocation overflow");
        T* pointer = nullptr;
        if (n) SPH_CUDA(cudaMalloc(reinterpret_cast<void**>(&pointer), n * sizeof(T)));
        return pointer;
    }

public:
    explicit Field(size_t n = 0) : pointer_(allocate(n)), size_(n), capacity_(n) {}
    ~Field() { if (pointer_) cudaFree(pointer_); }

    Field(const Field&) = delete;
    Field& operator=(const Field&) = delete;

    T* data() { return pointer_; }
    const T* data() const { return pointer_; }
    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }

    void swap(Field& other) noexcept {
        std::swap(pointer_, other.pointer_);
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
    }

    // Ordinary reserve/resize preserve the existing contents.
    void reserve(size_t n) {
        if (n <= capacity_) return;
        Field next(n);
        if (size_) SPH_CUDA(cudaMemcpy(next.data(), pointer_, size_ * sizeof(T), cudaMemcpyDeviceToDevice));
        next.size_ = size_;
        swap(next);
    }

    void resize(size_t n) {
        reserve(n);
        size_ = n;
    }

    // For temporary fields whose old values are obsolete. Retain capacity;
    // when growing, release old storage first and avoid copying old values.
    void resize_discard(size_t n) {
        if (n > capacity_) {
            constexpr size_t maximum = maximum_size;
            if (n > maximum) throw std::length_error("field allocation overflow");
            const size_t slack = n / 8;
            const size_t capacity = n <= maximum - slack ? n + slack : n;
            if (pointer_) SPH_CUDA(cudaFree(pointer_));
            pointer_ = nullptr;
            size_ = capacity_ = 0;
            pointer_ = allocate(capacity);
            capacity_ = capacity;
        }
        size_ = n;
    }
};

} // namespace sph
