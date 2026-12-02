// ej2km_metal: a small C interface to Metal for the Python host (ctypes). One device, one command queue.
//
// Every library is compiled from source with MTLMathModeSafe and "#pragma METAL fp contract(off)" prepended, so a
// float add or multiply is one IEEE single-precision rounding, never fused or reordered (measured on Apple M4:
// MTLMathModeSafe alone fuses a*b+c; the default and relaxed modes reassociate). The pragma cannot be left out by a
// kernel file; only the self-check's negative test asks for a build without it (EJM_COMPILE_NO_PRAGMA).
//
// Objects are returned as retained opaque pointers and freed with ejm_release. Errors come back as a nonzero status
// and a message in the caller's buffer. Thread-safe: Metal device and queue calls are thread-safe, and each command
// object belongs to one caller.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#define EJM_EXPORT extern "C" __attribute__((visibility("default")))

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static std::once_flag g_once;

enum {
    EJM_COMPILE_NO_PRAGMA = 1,   // for the self-check's negative test only
    EJM_COMPILE_SAFE_OFF = 2,    // ditto: the default (fast) math mode
};

static void put_err(char *err, int cap, NSString *s) {
    if (!err || cap <= 0) return;
    const char *c = s ? [s UTF8String] : "unknown error";
    snprintf(err, (size_t)cap, "%s", c ? c : "unknown error");
}

static void init_once() {
    std::call_once(g_once, [] {
        @autoreleasepool {
            g_dev = MTLCreateSystemDefaultDevice();
            if (g_dev) g_queue = [g_dev newCommandQueue];
        }
    });
}

EJM_EXPORT int ejm_abi(void) { return 2; }

EJM_EXPORT int ejm_init(void) {
    init_once();
    return (g_dev && g_queue) ? 0 : 1;
}

static int apple_family() {
    int best = 0;
    for (int f = 1001; f <= 1020; ++f)
        if ([g_dev supportsFamily:(MTLGPUFamily)f]) best = f - 1000;
    return best;
}

// JSON with the device's name and limits. Returns the length written, or -1 when there is no device or no room.
EJM_EXPORT int ejm_device_info(char *buf, int cap) {
    init_once();
    if (!g_dev) return -1;
    @autoreleasepool {
        NSString *s = [NSString stringWithFormat:
            @"{\"name\":\"%@\",\"apple_family\":%d,\"metal3\":%s,\"unified_memory\":%s,"
            @"\"max_threadgroup_memory\":%lu,\"max_threads_per_threadgroup\":%lu,"
            @"\"recommended_max_working_set\":%llu,\"max_buffer_length\":%lu}",
            g_dev.name, apple_family(), [g_dev supportsFamily:MTLGPUFamilyMetal3] ? "true" : "false",
            g_dev.hasUnifiedMemory ? "true" : "false", (unsigned long)g_dev.maxThreadgroupMemoryLength,
            (unsigned long)g_dev.maxThreadsPerThreadgroup.width, (unsigned long long)g_dev.recommendedMaxWorkingSetSize,
            (unsigned long)g_dev.maxBufferLength];
        const char *c = [s UTF8String];
        int n = (int)strlen(c);
        if (n + 1 > cap) return -1;
        memcpy(buf, c, (size_t)n + 1);
        return n;
    }
}

EJM_EXPORT void ejm_release(void *obj) {
    if (obj) CFRelease(obj);
}

// Compile MSL source. flags: 0 for every real kernel; EJM_COMPILE_* only for the self-check's negative tests.
EJM_EXPORT void *ejm_compile(const char *src, int flags, char *err, int errcap) {
    init_once();
    if (!g_dev) { put_err(err, errcap, @"no Metal device"); return nullptr; }
    @autoreleasepool {
        NSString *body = [NSString stringWithUTF8String:src];
        if (!body) { put_err(err, errcap, @"source is not UTF-8"); return nullptr; }
        NSString *full = (flags & EJM_COMPILE_NO_PRAGMA) ? body
                         : [@"#pragma METAL fp contract(off)\n" stringByAppendingString:body];
        MTLCompileOptions *o = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            o.mathMode = (flags & EJM_COMPILE_SAFE_OFF) ? MTLMathModeFast : MTLMathModeSafe;
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            o.fastMathEnabled = (flags & EJM_COMPILE_SAFE_OFF) ? YES : NO;
        }
        NSError *e = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:full options:o error:&e];
        if (!lib) { put_err(err, errcap, e.localizedDescription); return nullptr; }
        return (void *)CFBridgingRetain(lib);
    }
}

EJM_EXPORT void *ejm_pipeline(void *lib, const char *name, char *err, int errcap) {
    @autoreleasepool {
        id<MTLLibrary> l = (__bridge id<MTLLibrary>)lib;
        id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!f) { put_err(err, errcap, [NSString stringWithFormat:@"no function %s", name]); return nullptr; }
        NSError *e = nil;
        id<MTLComputePipelineState> p = [g_dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) { put_err(err, errcap, e.localizedDescription); return nullptr; }
        return (void *)CFBridgingRetain(p);
    }
}

EJM_EXPORT void ejm_pipeline_info(void *pso, int *max_threads, int *simd_width, int *static_tg_memory) {
    id<MTLComputePipelineState> p = (__bridge id<MTLComputePipelineState>)pso;
    *max_threads = (int)p.maxTotalThreadsPerThreadgroup;
    *simd_width = (int)p.threadExecutionWidth;
    *static_tg_memory = (int)p.staticThreadgroupMemoryLength;
}

// A buffer in shared (CPU and GPU) memory; *contents receives its CPU address. Zero-filled when zero != 0 (a buffer
// every reader writes before it reads, such as Tier-1's scratch, need not be).
EJM_EXPORT void *ejm_buffer(long long bytes, int zero, void **contents) {
    init_once();
    if (!g_dev || bytes < 0) return nullptr;
    @autoreleasepool {
        NSUInteger n = bytes > 0 ? (NSUInteger)bytes : 16;
        id<MTLBuffer> b = [g_dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if (!b) return nullptr;
        if (zero) memset(b.contents, 0, n);
        *contents = b.contents;
        return (void *)CFBridgingRetain(b);
    }
}

struct EjmCmd {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
};

EJM_EXPORT void *ejm_cmd_begin(void) {
    init_once();
    if (!g_queue) return nullptr;
    @autoreleasepool {
        EjmCmd *c = new EjmCmd();
        c->cb = [g_queue commandBuffer];
        c->enc = [c->cb computeCommandEncoder];   // serial: each dispatch sees the previous one's writes
        return c;
    }
}

// Encode one dispatch: buffers at indices 0..nbuf-1 (with byte offsets), then, when nargs > 0, the bytes of args
// at index nbuf. by_groups = 0: (gx, gy, gz) counts threads (the grid need not be a multiple of the group);
// 1: it counts threadgroups. tg_memory: bytes of dynamic threadgroup memory at index 0 (0 for none).
EJM_EXPORT int ejm_cmd_dispatch(void *cmd, void *pso, int nbuf, void **bufs, const long long *offs, int nargs,
                                const void *args, long long gx, long long gy, long long gz, int tx, int ty, int tz,
                                int by_groups, int tg_memory) {
    EjmCmd *c = (EjmCmd *)cmd;
    if (!c || !c->enc || !pso) return 1;
    @autoreleasepool {
        [c->enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
        for (int i = 0; i < nbuf; ++i)
            [c->enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:(NSUInteger)(offs ? offs[i] : 0) atIndex:(NSUInteger)i];
        if (nargs > 0) [c->enc setBytes:args length:(NSUInteger)nargs atIndex:(NSUInteger)nbuf];
        if (tg_memory > 0) [c->enc setThreadgroupMemoryLength:(NSUInteger)tg_memory atIndex:0];
        MTLSize g = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz);
        MTLSize t = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
        if (by_groups) [c->enc dispatchThreadgroups:g threadsPerThreadgroup:t];
        else [c->enc dispatchThreads:g threadsPerThreadgroup:t];
    }
    return 0;
}

// Commit and wait. gpu_ms receives the GPU's own start-to-end time of the command buffer. Frees the command.
EJM_EXPORT int ejm_cmd_end(void *cmd, double *gpu_ms, char *err, int errcap) {
    EjmCmd *c = (EjmCmd *)cmd;
    if (!c) return 1;
    int rc = 0;
    @autoreleasepool {
        [c->enc endEncoding];
        [c->cb commit];
        [c->cb waitUntilCompleted];
        if (c->cb.status != MTLCommandBufferStatusCompleted) {
            put_err(err, errcap, c->cb.error ? c->cb.error.localizedDescription : @"command buffer failed");
            rc = 2;
        }
        if (gpu_ms) *gpu_ms = (c->cb.GPUEndTime - c->cb.GPUStartTime) * 1e3;
        c->enc = nil;
        c->cb = nil;
    }
    delete c;
    return rc;
}
