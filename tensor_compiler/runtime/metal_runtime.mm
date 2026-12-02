#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <string>

namespace {
struct Context {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;

    Context() {
        if (!device) device = MTLCopyAllDevices().firstObject;
        queue = [device newCommandQueue];
    }
};
thread_local std::string error;
void save(NSError* detail, const char* fallback) {
    const char* message = detail.localizedDescription.UTF8String;
    error = message ? message : fallback;
}
}

extern "C" {
const char* tc_error() { return error.c_str(); }
void* tc_init() {
    @autoreleasepool {
        auto ctx = new Context;
        if (ctx->queue) return ctx;
        delete ctx;
        error = "No usable Metal device";
        return nullptr;
    }
}
void tc_destroy(void* ctx) { delete static_cast<Context*>(ctx); }
void tc_release(void* obj) { if (obj) (void)CFBridgingRelease(obj); }
void* tc_buffer(void* ctx, size_t bytes) {
    @autoreleasepool {
        auto device = static_cast<Context*>(ctx)->device;
        return (__bridge_retained void*)[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
}
void* tc_contents(void* obj) { return [(__bridge id<MTLBuffer>)obj contents]; }
void* tc_compile(void* ctx, const char* source) {
    @autoreleasepool {
        auto device = static_cast<Context*>(ctx)->device;
        NSError* detail = nil;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else
#endif
        {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                            options:options error:&detail];
        if (!library) { save(detail, "Metal library compilation failed"); return nullptr; }
        auto function = [library newFunctionWithName:@"tc_kernel"];
        auto pipeline = [device newComputePipelineStateWithFunction:function error:&detail];
        if (!pipeline) save(detail, "Metal pipeline creation failed");
        return (__bridge_retained void*)pipeline;
    }
}
int tc_dispatch(void* ctx, void* obj, void* const* kernels,
                const size_t* widths, const size_t* heights, size_t count) {
    @autoreleasepool {
        auto queue = static_cast<Context*>(ctx)->queue;
        auto command = [queue commandBuffer];
        if (!command) { error = "Metal command buffer allocation failed"; return 0; }
        for (size_t i = 0; i < count; ++i) {
            auto pipeline = (__bridge id<MTLComputePipelineState>)kernels[i];
            auto encoder = [command computeCommandEncoder];
            if (!encoder) { error = "Metal encoder allocation failed"; return 0; }
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:(__bridge id<MTLBuffer>)obj offset:0 atIndex:0];
            if (heights[i]) {
                if (pipeline.maxTotalThreadsPerThreadgroup < 256) {
                    [encoder endEncoding];
                    error = "Metal device cannot dispatch a 16×16 matmul tile";
                    return 0;
                }
                [encoder dispatchThreadgroups:MTLSizeMake((widths[i]+15)/16, (heights[i]+15)/16, 1)
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            } else {
                auto threads = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
                [encoder dispatchThreads:MTLSizeMake(widths[i], 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            [encoder endEncoding];
        }
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            save(command.error, "Metal dispatch failed");
            return 0;
        }
        return 1;
    }
}
}
