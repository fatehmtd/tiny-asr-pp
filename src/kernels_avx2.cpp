// AVX2 with FMA: Haswell and Zen on. Built with those extensions on: nothing here may be shared with code that runs on older CPUs.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define TINYASRPP_X86 1
#include "kernels_x86.inl"
namespace tinyasrpp {
Loops loops_avx2() { return all_loops(); }
Products products_avx2() { return {product<false>, product<true>}; }
}
#endif
