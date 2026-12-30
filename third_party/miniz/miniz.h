// Not miniz's own file: only what its decompressor needs, for src/gzip.cpp. The other files are those of
// https://github.com/richgel999/miniz, version 3.1.2 (commit 77d0dce8627735138c51770d1799a1ef48f2117d), unchanged.
#pragma once
#define MINIZ_NO_STDIO
#define MINIZ_NO_TIME
#define MINIZ_NO_MALLOC
#define MINIZ_LITTLE_ENDIAN 0 // it then reads byte by byte, which is right on any CPU
#define MINIZ_USE_UNALIGNED_LOADS_AND_STORES 0
#define MINIZ_HAS_64BIT_REGISTERS (SIZE_MAX > 0xffffffff)
#include <stdint.h>
#include "miniz_common.h"
#include "miniz_tinfl.h"
