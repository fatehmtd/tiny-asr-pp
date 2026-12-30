// AVX-VNNI: Alder Lake and Zen 5 on. Built with those extensions on: nothing here may be shared with code that runs on older CPUs.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#ifdef TINYASRPP_NO_AVXVNNI // the compiler does not know it
#include "kernels.h"
namespace tinyasrpp {
Products products_avxvnni() { return products_avx2(); }
}
#else
#define TINYASRPP_X86 2
#include "kernels_x86.inl"
namespace tinyasrpp {
Products products_avxvnni() { return {product<false>, product<true>}; }
}
#endif
#endif
