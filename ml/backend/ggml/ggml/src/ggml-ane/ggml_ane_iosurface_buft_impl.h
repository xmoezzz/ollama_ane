#pragma once

// Integration template: IOSurface-backed ggml buffer type.
//

#ifdef __APPLE__

#include "ane_iosurface_buffer.h"

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

ggml_backend_buffer_type_t ggml_backend_buffer_type_ane_iosurface(void);

IOSurfaceRef ggml_backend_buffer_ane_get_iosurface(ggml_backend_buffer_t buffer);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // __APPLE__
