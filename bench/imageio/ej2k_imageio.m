// Apple ImageIO's JPEG 2000 decoder, for bench/imageio_compare.py only (not part of the package).
// ejio_decode: CGImageSourceCreateWithData + CGImageSourceCreateImageAtIndex(0), then the image's own pixel bytes
// (CGDataProviderCopyData: no colour conversion, no redraw). Returns a retained CFDataRef or NULL; fills info.
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <stdint.h>

typedef struct {
    int32_t width, height, bits_per_component, bits_per_pixel, bytes_per_row;
    int32_t alpha_info, byte_order, is_float, color_model, color_components, images, status;
} ejio_info;

__attribute__((visibility("default")))
const void *ejio_decode(const uint8_t *bytes, size_t n, ejio_info *info) {
    @autoreleasepool {
        memset(info, 0, sizeof(*info));
        CFDataRef data = CFDataCreateWithBytesNoCopy(NULL, bytes, (CFIndex)n, kCFAllocatorNull);
        NSDictionary *opts = @{(id)kCGImageSourceShouldCache: @NO};
        CGImageSourceRef src = CGImageSourceCreateWithData(data, (__bridge CFDictionaryRef)opts);
        CFRelease(data);
        if (!src) { info->status = 1; return NULL; }
        info->images = (int32_t)CGImageSourceGetCount(src);
        CGImageRef img = info->images > 0 ? CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)opts)
                                          : NULL;
        CFRelease(src);
        if (!img) { info->status = 2; return NULL; }
        info->width = (int32_t)CGImageGetWidth(img);
        info->height = (int32_t)CGImageGetHeight(img);
        info->bits_per_component = (int32_t)CGImageGetBitsPerComponent(img);
        info->bits_per_pixel = (int32_t)CGImageGetBitsPerPixel(img);
        info->bytes_per_row = (int32_t)CGImageGetBytesPerRow(img);
        CGBitmapInfo bi = CGImageGetBitmapInfo(img);
        info->alpha_info = (int32_t)(bi & kCGBitmapAlphaInfoMask);
        info->byte_order = (int32_t)(bi & kCGBitmapByteOrderMask);
        info->is_float = (bi & kCGBitmapFloatComponents) ? 1 : 0;
        CGColorSpaceRef cs = CGImageGetColorSpace(img);
        info->color_model = cs ? (int32_t)CGColorSpaceGetModel(cs) : -1;
        info->color_components = cs ? (int32_t)CGColorSpaceGetNumberOfComponents(cs) : 0;
        CFDataRef px = CGDataProviderCopyData(CGImageGetDataProvider(img));
        CGImageRelease(img);
        if (!px) { info->status = 3; return NULL; }
        return px;
    }
}

__attribute__((visibility("default")))
const uint8_t *ejio_bytes(const void *h) { return CFDataGetBytePtr((CFDataRef)h); }

__attribute__((visibility("default")))
size_t ejio_length(const void *h) { return (size_t)CFDataGetLength((CFDataRef)h); }

__attribute__((visibility("default")))
void ejio_release(const void *h) { if (h) CFRelease((CFDataRef)h); }
