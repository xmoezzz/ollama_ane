#pragma once

#ifdef __APPLE__

#include <stddef.h>
#include <stdbool.h>
#include <IOSurface/IOSurface.h>

#ifdef __cplusplus
extern "C" {
#endif

// Host-side KV update: write fp16 data into a KV IOSurface at element offset.
// This is the reverse-aligned baseline behavior (host writes IOSurface).
void ane_kv_host_write_fp16(IOSurfaceRef io_kv, size_t dst_elem_offset, const _Float16 *src, size_t n_elems);

// Optional experimental device-side KV update.
// This capability is disabled by default and can only be enabled after a micro self-test passes.
//
// Call once during backend init.
bool ane_kv_update_probe_and_init(void);

// True iff device-side KV update is enabled (probe passed and env var opted-in).
bool ane_kv_update_device_enabled(void);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // __APPLE__
