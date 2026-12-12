// GT-VBAO main pass, 2 slices x 6 steps per side: 24 samples.

#define GTVBAO_SLICE_COUNT     2u
#define GTVBAO_STEPS_PER_SIDE  6u
#include "./gtvbao_main.hlsli"
