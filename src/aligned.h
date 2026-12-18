// A vector whose data starts at a cache line.
#pragma once
#include <cstddef>
#include <new>
#include <vector>

namespace stlsh {

template <class T>
struct CacheLineAllocator {
  using value_type = T;
  CacheLineAllocator() = default;
  template <class S>
  CacheLineAllocator(const CacheLineAllocator<S>&) {}
  T* allocate(size_t count) { return static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t(64))); }
  void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
  template <class S>
  bool operator==(const CacheLineAllocator<S>&) const { return true; }
  template <class S>
  bool operator!=(const CacheLineAllocator<S>&) const { return false; }
};

template <class T>
using AlignedVector = std::vector<T, CacheLineAllocator<T>>;

}  // namespace stlsh
