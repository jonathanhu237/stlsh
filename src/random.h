// Seeds. The directions and the random numbers of the test come from separate pseudorandom streams of one seed. The guarantee treats them as
// independent random numbers.
#pragma once
#include <cstdint>

namespace stlsh {

enum Stream : uint64_t { kDirections = 1, kUniforms = 74 };

inline uint64_t Mix(uint64_t z) {  // the finalizer of SplitMix64
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

inline uint64_t StreamSeed(uint64_t seed, uint64_t stream) {
  uint64_t h = Mix(seed + 0x9E3779B97F4A7C15ull);
  h = Mix(h ^ (stream * 0xD6E8FEB86659FD93ull + 0x632BE59BD9B4E019ull));
  return Mix(h ^ 0xE7037ED1A0B428DBull);
}

}  // namespace stlsh
