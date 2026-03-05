#pragma once

// IOSurface-backed memory block used for ggml device tensors.
//
// Reverse alignment:
// - ANE-main uses IOSurface as the I/O carrier for requests.
// - KV residency requires the KV tensors to be allocated in IOSurface-backed memory,
//   so decode updates can be incremental host writes into the same surface.

#ifdef __APPLE__

#include <stddef.h>
#include <IOSurface/IOSurface.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ane_iosurface_block {
    IOSurfaceRef surface;
    void *base;
    size_t size;
} ane_iosurface_block;

// Create a 1D IOSurface with width == size bytes (height == 1).
ane_iosurface_block ane_iosurface_alloc(size_t size_bytes);

// Release IOSurface.
void ane_iosurface_free(ane_iosurface_block *b);

// Lock/unlock for host access.
void ane_iosurface_lock(ane_iosurface_block *b);
void ane_iosurface_unlock(ane_iosurface_block *b);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // __APPLE__
