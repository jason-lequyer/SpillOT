#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr const char *source = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Parameters {
    uint height;
    uint width;
    uint patch;
    uint positions;
    uint entries;
    uint target;
};

struct Patch {
    uint minimum;
    uint maximum;
    uint positive;
    uint support;
};

kernel void patch_statistics(device const uint *image [[buffer(0)]],
                             device Patch *patches [[buffer(1)]],
                             constant Parameters &params [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
    if (index >= params.entries) return;
    uint channel = index / params.positions;
    uint position = index % params.positions;
    uint columns = params.width - params.patch + 1;
    uint start = (channel * params.height + position / columns) * params.width + position % columns;
    Patch patch = {0x7f800000u, 0u, 0x7f800000u, 0u};
    for (uint y = 0; y < params.patch; ++y) {
        for (uint x = 0; x < params.patch; ++x) {
            uint bits = image[start + y * params.width + x];
            uint magnitude = bits & 0x7fffffffu;
            if (magnitude >= 0x7f800000u || (bits != magnitude && magnitude != 0u)) {
                patch.support = 0xffffffffu;
                patches[index] = patch;
                return;
            }
            patch.minimum = min(patch.minimum, magnitude);
            patch.maximum = max(patch.maximum, magnitude);
            if (magnitude != 0u) {
                patch.positive = min(patch.positive, magnitude);
                ++patch.support;
            }
        }
    }
    if (patch.support == 0u) patch.positive = 0u;
    patches[index] = patch;
}

kernel void bright_overlap(device const uint *image [[buffer(0)]],
                           device const Patch *thresholds [[buffer(1)]],
                           constant Parameters &params [[buffer(2)]],
                           device uchar *passes [[buffer(3)]],
                           uint index [[thread_position_in_grid]]) {
    if (index >= params.entries) return;
    Patch thresholdsForPair = thresholds[index];
    if (thresholdsForPair.support == 0u) {
        passes[index] = 0;
        return;
    }
    uint position = index % params.positions;
    uint columns = params.width - params.patch + 1;
    uint start = (position / columns) * params.width + position % columns;
    uint plane = params.width * params.height;
    uint base = params.target * plane + start;
    uint donor = (index / params.positions) * plane + start;
    uint core = 0u;
    uint overlap = 0u;
    for (uint y = 0; y < params.patch; ++y) {
        for (uint x = 0; x < params.patch; ++x) {
            uint offset = y * params.width + x;
            uint a = image[base + offset] & 0x7fffffffu;
            if (a != 0u && a >= thresholdsForPair.minimum) {
                ++core;
                uint b = image[donor + offset] & 0x7fffffffu;
                if (b != 0u && b >= thresholdsForPair.maximum) ++overlap;
            }
        }
    }
    passes[index] = uchar(core != 0u && 5u * overlap >= 3u * core);
}
)METAL";

struct Parameters {
    uint32_t height, width, patch, positions, entries, target;
};

struct Patch {
    uint32_t minimum, maximum, positive, support;
};

static_assert(sizeof(Patch) == 16 && sizeof(Parameters) == 24, "Metal argument layout");

float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t to_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint32_t core_threshold(const Patch &patch) {
    float positive = from_bits(patch.positive);
    float offset = 0.2f * (from_bits(patch.maximum) - positive);
    return to_bits(positive + offset);
}

struct MetalGate {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> statistics;
    id<MTLComputePipelineState> overlap;

    bool dispatch(id<MTLComputePipelineState> pipeline, const Parameters &parameters,
                  id<MTLBuffer> image, id<MTLBuffer> patches, id<MTLBuffer> result) const {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:image offset:0 atIndex:0];
        [encoder setBuffer:patches offset:0 atIndex:1];
        [encoder setBytes:&parameters length:sizeof(parameters) atIndex:2];
        if (result) [encoder setBuffer:result offset:0 atIndex:3];
        NSUInteger threads = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger groups = (NSUInteger(parameters.entries) + threads - 1) / threads;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted;
    }

    bool evaluate(const float *pixels, uint8_t *output, int height, int width, int patch,
                  int channels, int target) const {
        if (!pixels || !output || patch < 1 || patch > 256 || height < patch || width < patch ||
            channels <= 0 || target < 0 || target >= channels) return false;
        uint64_t plane = uint64_t(height) * width;
        if (plane > std::numeric_limits<uint32_t>::max() / uint32_t(channels)) return false;
        uint32_t positions = uint32_t(height - patch + 1) * uint32_t(width - patch + 1);
        Parameters params = {uint32_t(height), uint32_t(width), uint32_t(patch), positions,
                             positions * uint32_t(channels), uint32_t(target)};
        id<MTLBuffer> image = [device newBufferWithBytes:pixels length:plane * channels * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> patches =
            [device newBufferWithLength:size_t(params.entries) * sizeof(Patch) options:MTLResourceStorageModeShared];
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> result =
            [device newBufferWithLength:params.entries options:MTLResourceStorageModeShared];
        if (!image || !patches || !result || !dispatch(statistics, params, image, patches, nil)) return false;
        Patch *values = static_cast<Patch *>(patches.contents);
        const Patch *bases = values + size_t(target) * positions;
        for (size_t i = 0; i < positions; ++i) {
            Patch base = bases[i];
            if (base.support == 0xffffffffu) return false;
            uint32_t base_threshold = core_threshold(base);
            float required_range = 0.1f * (from_bits(base.maximum) - from_bits(base.minimum));
            for (int channel = 0; channel < channels; ++channel) {
                Patch &donor = values[size_t(channel) * positions + i];
                if (donor.support == 0xffffffffu) return false;
                uint32_t donor_threshold = core_threshold(donor);
                bool contrast = from_bits(donor.maximum) - from_bits(donor.minimum) >= required_range;
                donor = {base_threshold, donor_threshold, 0, uint32_t(base.support >= 4u && contrast)};
            }
        }
        if (!dispatch(overlap, params, image, patches, result)) return false;
        std::memcpy(output, result.contents, params.entries);
        return true;
    }

    bool initialize() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        queue = [device newCommandQueue];
        if (!queue) return false;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                     options:nil error:&error];
        if (!library) return false;
        id<MTLFunction> statistics_function = [library newFunctionWithName:@"patch_statistics"];
        id<MTLFunction> overlap_function = [library newFunctionWithName:@"bright_overlap"];
        if (!statistics_function || !overlap_function) return false;
        statistics = [device newComputePipelineStateWithFunction:statistics_function error:&error];
        overlap = [device newComputePipelineStateWithFunction:overlap_function error:&error];
        if (!statistics || !overlap) return false;

        float test[5][16] = {};
        for (int i = 0; i < 5; ++i) test[0][i] = 1.f;
        test[0][5] = from_bits(1);
        test[0][15] = -0.f;
        std::fill_n(test[1], 3, 1.f);
        std::fill_n(test[2], 2, 1.f);
        std::fill_n(test[3], 16, 1.f);
        std::fill_n(test[4], 5, 0.01f);
        uint8_t actual[5] = {};
        const uint8_t expected[5] = {1, 1, 0, 0, 0};
        if (!evaluate(&test[0][0], actual, 4, 4, 4, 5, 0) ||
            std::memcmp(actual, expected, sizeof(actual))) return false;
        if (!evaluate(&test[0][0], actual, 4, 4, 4, 5, 2)) return false;
        for (uint8_t value : actual) if (value) return false;
        float small[16] = {};
        std::fill_n(small, 4, from_bits(1));
        uint8_t pass = 0;
        return evaluate(small, &pass, 4, 4, 4, 1, 0) && pass == 1;
    }
};

struct Context {
    MetalGate gate;
    bool ready;
    Context() : ready(gate.initialize()) {}
};

const Context &context() {
    static const Context state;
    return state;
}

}

extern "C" uint64_t spillot_device_bytes() {
    @autoreleasepool {
        @try {
            const Context &state = context();
            if (!state.ready || ![state.gate.device respondsToSelector:@selector(recommendedMaxWorkingSetSize)] ||
                ![state.gate.device respondsToSelector:@selector(currentAllocatedSize)]) return 0;
            uint64_t limit = state.gate.device.recommendedMaxWorkingSetSize;
            uint64_t allocated = state.gate.device.currentAllocatedSize;
            return limit > allocated ? limit - allocated : 0;
        } @catch (NSException *exception) {
            return 0;
        }
    }
}

extern "C" int gate(const float *image, uint8_t *result, int h, int w, int p, int n, int target) {
    @autoreleasepool {
        @try {
            const Context &state = context();
            return state.ready && state.gate.evaluate(image, result, h, w, p, n, target) ? 0 : 1;
        } @catch (NSException *exception) {
            return 1;
        }
    }
}
