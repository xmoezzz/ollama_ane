#ifdef __APPLE__

#include "ane_kv_update.h"

#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <dlfcn.h>

#include <math.h>
#include <string.h>

static bool g_kv_device_enabled = false;
static bool g_kv_probe_ran = false;

void ane_kv_host_write_fp16(IOSurfaceRef io_kv, size_t dst_elem_offset, const _Float16 *src, size_t n_elems) {
    if (!io_kv || !src || n_elems == 0) return;

    const size_t byte_off = dst_elem_offset * sizeof(_Float16);
    const size_t nbytes   = n_elems * sizeof(_Float16);

    IOSurfaceLock(io_kv, 0, NULL);
    uint8_t *base = (uint8_t *)IOSurfaceGetBaseAddress(io_kv);
    if (base) {
        memcpy(base + byte_off, src, nbytes);
    }
    IOSurfaceUnlock(io_kv, 0, NULL);
}

// Minimal private-ANE compilation harness copied in spirit from ANE-main.
// This is only used for a capability probe. If it fails, we fall back.

typedef struct {
    id model;
    NSString *tmp_dir;
} AneModel;

static Class g_D = Nil, g_I = Nil, g_AR = Nil, g_AIO = Nil;

static void ane_private_init_once(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        g_D  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        g_I  = NSClassFromString(@"_ANEInMemoryModel");
        g_AR = NSClassFromString(@"_ANERequest");
        g_AIO= NSClassFromString(@"_ANEIOSurfaceObject");
    });
}

static IOSurfaceRef make_surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @0,
    });
}

static AneModel compile_model(NSString *mil) {
    AneModel m = {nil, nil};
    if (!g_D || !g_I) return m;

    NSData *md = [mil dataUsingEncoding:NSUTF8StringEncoding];
    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(g_D, @selector(modelWithMILText:weights:optionsPlist:), md, @{}, nil);
    if (!desc) return m;

    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(g_I, @selector(inMemoryModelWithDescriptor:), desc);
    if (!mdl) return m;

    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    [[NSFileManager defaultManager] createDirectoryAtPath:td withIntermediateDirectories:YES attributes:nil error:nil];
    [md writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];

    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    if (!ok) {
        [[NSFileManager defaultManager] removeItemAtPath:td error:nil];
        return m;
    }
    ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    if (!ok) {
        [[NSFileManager defaultManager] removeItemAtPath:td error:nil];
        return m;
    }

    m.model = mdl;
    m.tmp_dir = td;
    return m;
}

static void cleanup_model(AneModel *m) {
    if (!m || !m->model) return;
    NSError *e = nil;
    ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(m->model, @selector(unloadWithQoS:error:), 21, &e);
    [[NSFileManager defaultManager] removeItemAtPath:m->tmp_dir error:nil];
    m->model = nil;
    m->tmp_dir = nil;
}

static bool run_scatter_nd_probe(void) {

    const int K = 4;
    const int D = 4;

    // NOTE: scatter_nd is NOT reverse-confirmed for KV writes.
    // We only enable device-side KV update if this probe *compiles and matches*.

    NSString *mil = [NSString stringWithFormat:
        @"program(1.3)\n"
        "[buildInfo = dict<string, string>({{\\\"coremlc-component-MIL\\\",\\\"3510.2.1\\\"},"
        "{\\\"coremlc-version\\\",\\\"3505.4.1\\\"},{\\\"coremltools-component-milinternal\\\",\\\"\\\"},"
        "{\\\"coremltools-version\\\",\\\"9.0\\\"}})]\n"
        "{\n"
        "  func main<ios18>(tensor<fp16, [%d, %d]> kv, tensor<int32, [1, 1]> idx, tensor<fp16, [1, %d]> upd) {\n"
        "    tensor<fp16, [%d, %d]> out = scatter_nd(data = kv, indices = idx, updates = upd, mode = string(\\\"update\\\"))[name = string(\\\"kv_upd\\\")];\n"
        "  } -> (out);\n"
        "}\n",
        K, D, D, K, D];

    AneModel m = compile_model(mil);
    if (!m.model) return false;

    IOSurfaceRef io_kv  = make_surface((size_t)K * (size_t)D * 2);
    IOSurfaceRef io_idx = make_surface((size_t)4);
    IOSurfaceRef io_upd = make_surface((size_t)D * 2);
    IOSurfaceRef io_out = make_surface((size_t)K * (size_t)D * 2);

    if (!io_kv || !io_idx || !io_upd || !io_out) {
        if (io_kv) CFRelease(io_kv);
        if (io_idx) CFRelease(io_idx);
        if (io_upd) CFRelease(io_upd);
        if (io_out) CFRelease(io_out);
        cleanup_model(&m);
        return false;
    }

    // Init kv with row-major values 0..15.
    IOSurfaceLock(io_kv, 0, NULL);
    _Float16 *kv = (_Float16 *)IOSurfaceGetBaseAddress(io_kv);
    for (int i = 0; i < K*D; i++) kv[i] = (_Float16)(float)i;
    IOSurfaceUnlock(io_kv, 0, NULL);

    // idx = 2 (update row 2)
    IOSurfaceLock(io_idx, 0, NULL);
    int32_t *idx = (int32_t *)IOSurfaceGetBaseAddress(io_idx);
    idx[0] = 2;
    IOSurfaceUnlock(io_idx, 0, NULL);

    // upd row values = 100..103
    IOSurfaceLock(io_upd, 0, NULL);
    _Float16 *upd = (_Float16 *)IOSurfaceGetBaseAddress(io_upd);
    for (int j = 0; j < D; j++) upd[j] = (_Float16)(100.0f + (float)j);
    IOSurfaceUnlock(io_upd, 0, NULL);

    id w_kv  = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), io_kv);
    id w_idx = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), io_idx);
    id w_upd = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), io_upd);
    id w_out = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO, @selector(objectWithIOSurface:), io_out);

    NSArray *inArr = @[w_kv, w_idx, w_upd];
    NSArray *inIdx = @[@0, @1, @2];

    id req = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
        g_AR, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        inArr, inIdx, @[w_out], @[@0], nil, nil, @0);

    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        m.model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);

    bool pass = false;
    if (ok) {
        IOSurfaceLock(io_out, kIOSurfaceLockReadOnly, NULL);
        _Float16 *out = (_Float16 *)IOSurfaceGetBaseAddress(io_out);
        pass = true;
        // Verify row 2 replaced.
        for (int r = 0; r < K; r++) {
            for (int c = 0; c < D; c++) {
                const int idx0 = r*D + c;
                float v = (float)out[idx0];
                float exp = (r == 2) ? (100.0f + (float)c) : (float)idx0;
                if (fabsf(v - exp) > 0.5f) {
                    pass = false;
                    break;
                }
            }
            if (!pass) break;
        }
        IOSurfaceUnlock(io_out, kIOSurfaceLockReadOnly, NULL);
    }

    CFRelease(io_kv);
    CFRelease(io_idx);
    CFRelease(io_upd);
    CFRelease(io_out);
    cleanup_model(&m);

    return pass;
}

bool ane_kv_update_probe_and_init(void) {
    if (g_kv_probe_ran) return g_kv_device_enabled;
    g_kv_probe_ran = true;

    const char *opt = getenv("GGML_ANE_EXPERIMENTAL_DEVICE_KV_UPDATE");
    if (!opt || !*opt) {
        g_kv_device_enabled = false;
        return false;
    }

    @autoreleasepool {
        ane_private_init_once();
        if (!g_D || !g_I || !g_AR || !g_AIO) {
            fprintf(stderr, "[GGML-ANE] device KV update probe: missing private ANE classes\n");
            g_kv_device_enabled = false;
            return false;
        }

        bool pass = run_scatter_nd_probe();
        if (!pass) {
            fprintf(stderr, "[GGML-ANE] device KV update probe: FAILED (fall back to host IOSurface writes)\n");
            g_kv_device_enabled = false;
            return false;
        }

        fprintf(stderr, "[GGML-ANE] device KV update probe: PASSED (enabling experimental device-side KV update)\n");
        g_kv_device_enabled = true;
        return true;
    }
}

bool ane_kv_update_device_enabled(void) {
    return g_kv_device_enabled;
}

#endif // __APPLE__
