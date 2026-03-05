#pragma once

#ifdef __APPLE__

#include <stdint.h>
#include <IOSurface/IOSurface.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fill a fp16 causal attention mask into an IOSurface-backed buffer.
//
// Layout matches MIL: tensor<fp16, [1, 1, q_len, kv_len]>, stored as a flat row-major array.
//
// Mask value convention follows ANE-main:
// - allowed: 0
// - disallowed: -65504 (fp16 -inf)
//
// For decode (q_len < kv_len), the query rows are assumed to correspond to the last q_len tokens,
// so row i has absolute position (kv_len - q_len + i).
void ane_fill_causal_mask_fp16(IOSurfaceRef io_mask, int q_len, int kv_len);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // __APPLE__
