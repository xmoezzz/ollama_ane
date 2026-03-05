#ifdef __APPLE__

#include "ane_attention_mask.h"

#include <string.h>

void ane_fill_causal_mask_fp16(IOSurfaceRef io_mask, int q_len, int kv_len) {
    if (!io_mask || q_len <= 0 || kv_len <= 0) return;

    const int64_t n = (int64_t)q_len * (int64_t)kv_len;

    IOSurfaceLock(io_mask, 0, NULL);
    void *base = IOSurfaceGetBaseAddress(io_mask);
    if (!base) {
        IOSurfaceUnlock(io_mask, 0, NULL);
        return;
    }

    // fp16
    _Float16 *p = (_Float16 *)base;

    for (int i = 0; i < q_len; i++) {
        const int abs_t = (kv_len - q_len) + i;
        for (int j = 0; j < kv_len; j++) {
            const int64_t idx = (int64_t)i * (int64_t)kv_len + j;
            p[idx] = (j <= abs_t) ? (_Float16)0.0f : (_Float16)(-65504.0f);
        }
    }

    // If the IOSurface is larger than n*2 bytes, keep remaining bytes unchanged.
    (void)n;
    IOSurfaceUnlock(io_mask, 0, NULL);
}

#endif // __APPLE__
