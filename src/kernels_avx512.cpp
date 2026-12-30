// AVX-512 with VNNI: Ice Lake and Zen 4 on. Built with those extensions on: nothing here may be shared with code that runs on older CPUs.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define TINYASRPP_X86 3
#include "kernels_x86.inl"
namespace tinyasrpp {
Loops loops_avx512() { return all_loops(); }
Products products_avx512() { return {product<false>, product<true>}; }
}
#endif
