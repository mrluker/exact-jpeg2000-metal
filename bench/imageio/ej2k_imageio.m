// Apple ImageIO's JPEG 2000 decoder, for bench/imageio_compare.py only (not part of the package).
// ejio_decode(bytes, n, mode, info): returns a retained CFDataRef of pixels, or NULL; fills info. Modes:
//   0 "default"    CGImageSourceCreateWithData + CGImageSourceCreateImageAtIndex(0) with default options, then the
//                  image's own pixel bytes (CGDataProviderCopyData: no colour conversion, no redraw)
//   1 "float"      the same with kCGImageSourceShouldAllowFloat = true
//   2 "hdr"        the same with kCGImageSourceDecodeRequest = kCGImageSourceDecodeToHDR (macOS 14 and later)
//   3 "redraw16"   mode 0's image drawn into a 16-bit-per-component CGBitmapContext in the image's own colour space
//   4 "coreimage"  CIImage from the data (no colour space applied), rendered by a CIContext with no working or
//                  output colour space and a float working format, to 16-bit RGBA (kCIFormatRGBA16)
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#include <stdint.h>

typedef struct {
    int32_t width, height, bits_per_component, bits_per_pixel, bytes_per_row;
    int32_t alpha_info, byte_order, is_float, color_model, color_components, images, status;
} ejio_info;

static void describe(CGImageRef img, ejio_info *info) {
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
}

static CGImageRef source_image(const uint8_t *bytes, size_t n, int mode, ejio_info *info) {
    CFDataRef data = CFDataCreateWithBytesNoCopy(NULL, bytes, (CFIndex)n, kCFAllocatorNull);
    NSMutableDictionary *opts = [@{(id)kCGImageSourceShouldCache: @NO} mutableCopy];
    if (mode == 1) opts[(id)kCGImageSourceShouldAllowFloat] = @YES;
    if (mode == 2) opts[(id)kCGImageSourceDecodeRequest] = (id)kCGImageSourceDecodeToHDR;
    CGImageSourceRef src = CGImageSourceCreateWithData(data, (__bridge CFDictionaryRef)opts);
    CFRelease(data);
    if (!src) { info->status = 1; return NULL; }
    info->images = (int32_t)CGImageSourceGetCount(src);
    CGImageRef img = info->images > 0 ? CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)opts)
                                      : NULL;
    CFRelease(src);
    if (!img) info->status = 2;
    return img;
}

__attribute__((visibility("default")))
const void *ejio_decode_mode(const uint8_t *bytes, size_t n, int mode, ejio_info *info) {
    @autoreleasepool {
        memset(info, 0, sizeof(*info));
        if (mode == 4) {
            NSData *d = [NSData dataWithBytesNoCopy:(void *)bytes length:n freeWhenDone:NO];
            CIImage *ci = [CIImage imageWithData:d options:@{kCIImageColorSpace: [NSNull null]}];
            if (!ci) { info->status = 2; return NULL; }
            CIContext *ctx = [CIContext contextWithOptions:@{kCIContextWorkingColorSpace: [NSNull null],
                                                             kCIContextOutputColorSpace: [NSNull null],
                                                             kCIContextWorkingFormat: @(kCIFormatRGBAf)}];
            CGRect r = ci.extent;
            size_t w = (size_t)r.size.width, h = (size_t)r.size.height, row = w * 8;
            NSMutableData *out = [NSMutableData dataWithLength:row * h];
            [ctx render:ci toBitmap:out.mutableBytes rowBytes:(ptrdiff_t)row bounds:r format:kCIFormatRGBA16
             colorSpace:nil];
            info->images = 1;
            info->width = (int32_t)w; info->height = (int32_t)h;
            info->bits_per_component = 16; info->bits_per_pixel = 64; info->bytes_per_row = (int32_t)row;
            info->alpha_info = 3;                       // RGBA, alpha last (straight; opaque images give 65535)
            info->byte_order = 4096;                    // kCIFormatRGBA16: native (little) endian
            info->color_model = -2;                     // none: Core Image, no colour space
            return CFBridgingRetain(out);
        }
        CGImageRef img = source_image(bytes, n, mode == 3 ? 0 : mode, info);
        if (!img) return NULL;
        if (mode == 3) {
            CGColorSpaceRef cs = CGImageGetColorSpace(img);
            size_t nc = cs ? CGColorSpaceGetNumberOfComponents(cs) : 3;
            if (!cs || (nc != 1 && nc != 3)) { CGImageRelease(img); info->status = 4; return NULL; }
            size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
            size_t bpp = nc == 1 ? 16 : 64, row = w * bpp / 8;
            CGBitmapInfo bi = (nc == 1 ? kCGImageAlphaNone : kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder16Little;
            NSMutableData *out = [NSMutableData dataWithLength:row * h];
            CGContextRef ctx = CGBitmapContextCreate(out.mutableBytes, w, h, 16, row, cs, bi);
            if (!ctx) { CGImageRelease(img); info->status = 5; return NULL; }
            CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
            CGContextSetBlendMode(ctx, kCGBlendModeCopy);
            CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
            CGContextRelease(ctx);
            info->width = (int32_t)w; info->height = (int32_t)h;
            info->bits_per_component = 16; info->bits_per_pixel = (int32_t)bpp; info->bytes_per_row = (int32_t)row;
            info->alpha_info = (int32_t)(bi & kCGBitmapAlphaInfoMask);
            info->byte_order = (int32_t)(bi & kCGBitmapByteOrderMask);
            info->color_model = (int32_t)CGColorSpaceGetModel(cs);
            info->color_components = (int32_t)nc;
            CGImageRelease(img);
            return CFBridgingRetain(out);
        }
        describe(img, info);
        CFDataRef px = CGDataProviderCopyData(CGImageGetDataProvider(img));
        CGImageRelease(img);
        if (!px) { info->status = 3; return NULL; }
        return px;
    }
}

__attribute__((visibility("default")))
const void *ejio_decode(const uint8_t *bytes, size_t n, ejio_info *info) {
    return ejio_decode_mode(bytes, n, 0, info);
}

__attribute__((visibility("default")))
const uint8_t *ejio_bytes(const void *h) { return CFDataGetBytePtr((CFDataRef)h); }

__attribute__((visibility("default")))
size_t ejio_length(const void *h) { return (size_t)CFDataGetLength((CFDataRef)h); }

__attribute__((visibility("default")))
void ejio_release(const void *h) { if (h) CFRelease((CFDataRef)h); }
