/* BFB testing (StormSPEED): order-independent fingerprint of an array of doubles, shared by
 * the Fortran theta-l and the C++ theta-l_kokkos stage fingerprints (bfb_stage_hash_mod.F90,
 * prim_step.cpp), so the two implementations can be compared stage by stage without
 * mapping their array layouts: *acc += sum over values of mix(bits), mod 2^64, with -0.0
 * counted as +0.0.  Equal multisets of values give equal sums. */
#ifdef HOMMEXX_BFB_TESTING
#include <stdint.h>
#include <string.h>
void homme_bfb_stage_fold_acc (uint64_t* acc, const double* a, long n) {
  uint64_t s = *acc;
  for (long i = 0; i < n; ++i) {
    uint64_t b, z;
    memcpy(&b, &a[i], sizeof b);
    if (b == 0x8000000000000000ULL) b = 0;
    z = b + 0x9E3779B97F4A7C15ULL;               /* splitmix64 finalizer */
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    s += z ^ (z >> 31);
  }
  *acc = s;
}
#endif
