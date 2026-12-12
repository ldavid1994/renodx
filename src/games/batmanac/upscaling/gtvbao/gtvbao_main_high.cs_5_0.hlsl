// GT-VBAO main pass, 3 slices x 8 steps per side: 48 samples.

#define GTVBAO_SLICE_COUNT     3u
#define GTVBAO_STEPS_PER_SIDE  8u
#include "./gtvbao_main.hlsli"
