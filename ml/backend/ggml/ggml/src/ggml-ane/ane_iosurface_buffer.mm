#ifdef __APPLE__

#include "ane_iosurface_buffer.h"

#import <Foundation/Foundation.h>

ane_iosurface_block ane_iosurface_alloc(size_t size_bytes) {
    ane_iosurface_block b;
    b.surface = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(size_bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(size_bytes),
        (id)kIOSurfaceAllocSize: @(size_bytes),
        (id)kIOSurfacePixelFormat: @0,
    });
    b.base = b.surface ? IOSurfaceGetBaseAddress(b.surface) : NULL;
    b.size = size_bytes;
    return b;
}

void ane_iosurface_free(ane_iosurface_block *b) {
    if (!b || !b->surface) return;
    CFRelease(b->surface);
    b->surface = NULL;
    b->base = NULL;
    b->size = 0;
}

void ane_iosurface_lock(ane_iosurface_block *b) {
    if (!b || !b->surface) return;
    IOSurfaceLock(b->surface, 0, NULL);
    b->base = IOSurfaceGetBaseAddress(b->surface);
}

void ane_iosurface_unlock(ane_iosurface_block *b) {
    if (!b || !b->surface) return;
    IOSurfaceUnlock(b->surface, 0, NULL);
}

#endif // __APPLE__
