// GT-VBAO main pass, 1 slice x 6 steps per side: 12 samples.

#define GTVBAO_SLICE_COUNT     1u
#define GTVBAO_STEPS_PER_SIDE  6u
#include "./gtvbao_main.hlsli"
