#ifdef __APPLE__

// Prefer a relative include that works regardless of include paths.
#if __has_include("../ggml-backend-impl.h")
#include "../ggml-backend-impl.h"
#elif __has_include("ggml-backend-impl.h")
#include "ggml-backend-impl.h"
#else
#error "ggml-backend-impl.h not found (Ollama ggml backend API v2 required)"
#endif

#include "ggml_ane_iosurface_buft_impl.h"

#include <IOSurface/IOSurface.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

//
// IOSurface-backed ggml buffer type for GGML_BACKEND_API_VERSION=2 (Ollama vendored ggml)
//
// Key differences vs older ggml backends:
//   - ggml_backend_buffer_i has NO get_name/get_size in API v2.
//   - ggml_backend_buffer_init signature: (buft, iface, context, size).
//   - There is NO ggml_backend_buffer_type_init helper; buffer type is a struct you construct.
//

// ---- Buffer implementation ----

typedef struct {
    ane_iosurface_block block;
} ane_ggml_buffer_ctx;

static void ane_buf_free_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return;

    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    if (ctx) {
        ane_iosurface_free(&ctx->block);
        free(ctx);
    }
}

static void * ane_buf_get_base(ggml_backend_buffer_t buffer) {
    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    return ctx ? ctx->block.base : NULL;
}

static ggml_status ane_buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor *tensor) {
    (void)buffer;
    (void)tensor;
    // For a plain host-mappable buffer type with standard layout, ggml allocators
    // will set tensor->data based on buffer base + offset. No extra metadata needed.
    return GGML_STATUS_SUCCESS;
}

static void ane_buf_memset_tensor(ggml_backend_buffer_t buffer,
                                  ggml_tensor *tensor,
                                  uint8_t value,
                                  size_t offset,
                                  size_t size) {
    (void)buffer;
    if (!tensor || !tensor->data || size == 0) return;

    // tensor->data points into the IOSurface mapping (standard ggml layout).
    uint8_t *dst = (uint8_t *) tensor->data + offset;

    // Lock the underlying IOSurface for CPU access.
    // (Even if tensor->data is a direct pointer, lock/unlock keeps semantics aligned.)
    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    if (!ctx || !ctx->block.surface) return;

    ane_iosurface_lock(&ctx->block);
    memset(dst, value, size);
    ane_iosurface_unlock(&ctx->block);
}

static void ane_buf_set_tensor(ggml_backend_buffer_t buffer,
                               ggml_tensor *tensor,
                               const void *data,
                               size_t offset,
                               size_t size) {
    if (!tensor || !tensor->data || !data || size == 0) return;

    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    if (!ctx || !ctx->block.surface) return;

    uint8_t *dst = (uint8_t *) tensor->data + offset;

    ane_iosurface_lock(&ctx->block);
    memcpy(dst, data, size);
    ane_iosurface_unlock(&ctx->block);
}

static void ane_buf_get_tensor(ggml_backend_buffer_t buffer,
                               const ggml_tensor *tensor,
                               void *data,
                               size_t offset,
                               size_t size) {
    if (!tensor || !tensor->data || !data || size == 0) return;

    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    if (!ctx || !ctx->block.surface) return;

    const uint8_t *src = (const uint8_t *) tensor->data + offset;

    ane_iosurface_lock(&ctx->block);
    memcpy(data, src, size);
    ane_iosurface_unlock(&ctx->block);
}

// Optional in API v2. We can decline and let higher layers fall back to generic copy paths.
static bool ane_buf_cpy_tensor(ggml_backend_buffer_t buffer,
                               const ggml_tensor *src,
                               ggml_tensor *dst) {
    (void)buffer;
    (void)src;
    (void)dst;
    return false;
}

static void ane_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    if (!ctx || !ctx->block.surface || !ctx->block.base) return;

    ane_iosurface_lock(&ctx->block);
    memset(ctx->block.base, value, ctx->block.size);
    ane_iosurface_unlock(&ctx->block);
}

static void ane_buf_reset(ggml_backend_buffer_t buffer) {
    (void)buffer;
    // No tensor extras; nothing to reset.
}

static ggml_backend_buffer_i ane_buf_iface(void) {
    ggml_backend_buffer_i iface;
    memset(&iface, 0, sizeof(iface));

    iface.free_buffer   = ane_buf_free_buffer;
    iface.get_base      = ane_buf_get_base;
    iface.init_tensor   = ane_buf_init_tensor;     // enum ggml_status (*)(...)
    iface.memset_tensor = ane_buf_memset_tensor;
    iface.set_tensor    = ane_buf_set_tensor;
    iface.get_tensor    = ane_buf_get_tensor;
    iface.cpy_tensor    = ane_buf_cpy_tensor;      // optional; return false if unsupported
    iface.clear         = ane_buf_clear;
    iface.reset         = ane_buf_reset;           // optional

    return iface;
}

// ---- Buffer type implementation ----

// IMPORTANT: supports_buft in devices (Metal-style) typically compares buft->iface.get_name
// by function pointer equality. So this must be a unique function.
static const char * ggml_backend_ane_iosurface_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "ANE_IOSurface";
}

static size_t ggml_backend_ane_iosurface_buft_get_alignment(ggml_backend_buffer_type_t /*buft*/) {
    // IOSurface base is at least page-aligned. 4096 is safe.
    return 4096;
}

// Optional in API v2: if you set this to NULL, ggml defaults to SIZE_MAX.
// Keeping explicit SIZE_MAX here is fine.
static size_t ggml_backend_ane_iosurface_buft_get_max_size(ggml_backend_buffer_type_t /*buft*/) {
    return (size_t) -1;
}

// Optional in API v2: if NULL, ggml defaults to ggml_nbytes(tensor).
static size_t ggml_backend_ane_iosurface_buft_get_alloc_size(ggml_backend_buffer_type_t /*buft*/,
                                                             const ggml_tensor *tensor) {
    // Standard ggml layout in a flat mapping.
    return ggml_nbytes(tensor);
}

static bool ggml_backend_ane_iosurface_buft_is_host(ggml_backend_buffer_type_t /*buft*/) {
    // Host-mappable and standard layout.
    return true;
}

static ggml_backend_buffer_t ggml_backend_ane_iosurface_buft_alloc_buffer(ggml_backend_buffer_type_t buft,
                                                                          size_t size) {
    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->block = ane_iosurface_alloc(size);
    if (!ctx->block.surface || !ctx->block.base) {
        ane_iosurface_free(&ctx->block);
        free(ctx);
        return NULL;
    }

    ggml_backend_buffer_i iface = ane_buf_iface();

    // API v2 signature: (buft, iface, context, size)
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, iface, ctx, size);
    if (!buffer) {
        ane_iosurface_free(&ctx->block);
        free(ctx);
        return NULL;
    }

    return buffer;
}

// ---- Public entrypoints ----

ggml_backend_buffer_type_t ggml_backend_buffer_type_ane_iosurface(void) {
    // Static, one-time init.
    static ggml_backend_buffer_type s_buft;
    static bool s_inited = false;

    if (!s_inited) {
        memset(&s_buft, 0, sizeof(s_buft));
        s_buft.iface.get_name       = ggml_backend_ane_iosurface_buft_get_name;
        s_buft.iface.alloc_buffer   = ggml_backend_ane_iosurface_buft_alloc_buffer;
        s_buft.iface.get_alignment  = ggml_backend_ane_iosurface_buft_get_alignment;
        s_buft.iface.get_max_size   = ggml_backend_ane_iosurface_buft_get_max_size;
        s_buft.iface.get_alloc_size = ggml_backend_ane_iosurface_buft_get_alloc_size;
        s_buft.iface.is_host        = ggml_backend_ane_iosurface_buft_is_host;
        s_buft.iface.noalloc_buffer = NULL;

        s_buft.device   = NULL;
        s_buft.context  = NULL;
        s_buft.no_alloc = false;

        s_inited = true;
    }

    return &s_buft;
}

IOSurfaceRef ggml_backend_buffer_ane_get_iosurface(ggml_backend_buffer_t buffer) {
    if (!buffer) return NULL;
    ane_ggml_buffer_ctx *ctx = (ane_ggml_buffer_ctx *) buffer->context;
    return (ctx && ctx->block.surface) ? ctx->block.surface : NULL;
}

#endif // __APPLE__