#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <AVFoundation/AVFoundation.h>
#import <AppKit/AppKit.h>
#include <cstdio>
#include <vector>
#include <unistd.h>
#import "window.h"
#import "overlay.h"
using namespace std;
void fail(NSString *why) {
  fprintf(stderr, "%s\n", why.UTF8String);
  exit(2);
}
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 5)
      return 1;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev)
      fail(@"Apple Metal device unavailable");
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1])
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib)
      fail(err.localizedDescription);
    auto pipeline = [&](NSString *v, NSString *f, MTLPixelFormat format, bool depth) {
      MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib newFunctionWithName:v];
      d.fragmentFunction = [lib newFunctionWithName:f];
      d.colorAttachments[0].pixelFormat = format;
      if (depth)
        d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      NSError *e = nil;
      id<MTLRenderPipelineState> r = [dev newRenderPipelineStateWithDescriptor:d error:&e];
      if (!r)
        fail(e.localizedDescription);
      return r;
    };
    auto sh = pipeline(@"shadowVS", @"shadowFS", MTLPixelFormatR32Float, true);
    auto main = pipeline(@"vs", @"surface", MTLPixelFormatRGBA16Float, true);
    auto final = pipeline(@"full", @"finish", MTLPixelFormatBGRA8Unorm, false);
    FILE *in = fopen(argv[2], "rb");
    if (!in)
      return 2;
    auto readbuf = [&](void *p, size_t n) {
      if (fread(p, 1, n, in) != n)
        fail(@"scene truncated");
    };
    uint32_t h[8];
    readbuf(h, sizeof(h));
    auto [nv, ni, nb, nf, w, ht, fps, rate] = h;
    NSArray *fields =
        [NSJSONSerialization JSONObjectWithData:[@(argv[4]) dataUsingEncoding:NSUTF8StringEncoding]
                                        options:0
                                          error:&err];
    if (!fields)
      fail(err.localizedDescription);
    auto caption = captionTexture(dev, w, ht, fields);
    int lastCleared = -1;
    auto buf = [&](long bytes) {
      id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      readbuf(b.contents, bytes);
      return b;
    };
    auto v = buf(nv * 48), idx = buf(ni * 4);
    auto tex = [&](int W, int H, MTLPixelFormat fmt) {
      auto *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:W
                                                                  height:H
                                                               mipmapped:NO];
      d.storageMode = MTLStorageModePrivate;
      d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      return [dev newTextureWithDescriptor:d];
    };
    int S = w > 1600 ? 3072 : 1536;
    auto shColor = tex(S, S, MTLPixelFormatR32Float),
         shDepth = tex(S, S, MTLPixelFormatDepth32Float);
    auto color = tex(w, ht, MTLPixelFormatRGBA16Float),
         depth = tex(w, ht, MTLPixelFormatDepth32Float);
    auto *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    auto depthState = [dev newDepthStencilStateWithDescriptor:dd];
    auto queue = [dev newCommandQueue];
    NSString *path = [@(argv[3]) stringByStandardizingPath];
    if (!path.isAbsolutePath)
      path =
          [NSFileManager.defaultManager.currentDirectoryPath stringByAppendingPathComponent:path];
    bool png = [path.pathExtension isEqualToString:@"png"];
    bool interactive = strcmp(argv[3], "WINDOW") == 0;
    Playback playback;
    if (interactive)
      playback.open(dev, w, ht);
    AVAssetWriter *writer = nil;
    AVAssetWriterInput *input = nil;
    AVAssetWriterInputPixelBufferAdaptor *adaptor = nil;
    CVMetalTextureCacheRef cache = nil;
    CVMetalTextureCacheCreate(nil, nil, dev, nil, &cache);
    if (!png && !interactive) {
      writer = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:path]
                                         fileType:AVFileTypeMPEG4
                                            error:&err];
      if (!writer)
        fail(err.localizedDescription);
      NSDictionary *opts = @{
        AVVideoCodecKey : AVVideoCodecTypeHEVC,
        AVVideoWidthKey : @(w),
        AVVideoHeightKey : @(ht),
        AVVideoCompressionPropertiesKey : @{
          AVVideoAverageBitRateKey : @(rate),
          AVVideoExpectedSourceFrameRateKey : @(fps),
          AVVideoMaxKeyFrameIntervalKey : @(fps * 2)
        }
      };
      input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                 outputSettings:opts];
      NSDictionary *pb = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        (id)kCVPixelBufferWidthKey : @(w),
        (id)kCVPixelBufferHeightKey : @(ht),
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{}
      };
      adaptor = [AVAssetWriterInputPixelBufferAdaptor
          assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                     sourcePixelBufferAttributes:pb];
      [writer addInput:input];
      if (![writer startWriting])
        fail(writer.error.localizedDescription);
      [writer startSessionAtSourceTime:kCMTimeZero];
    }
    const auto offset = ftell(in);
    const char *stop = getenv("TRINKLE_PREVIEW_FRAMES");
    if (!stop)
      stop = getenv("LENAT_PREVIEW_FRAMES");
    if (!stop)
      stop = getenv("JEPA_PREVIEW_FRAMES");
    for (int k = 0; interactive || k < nf; k++) {
      @autoreleasepool {
        id<CAMetalDrawable> drawable = nil;
        if (interactive) {
          int index = playback.tick(fps, nf);
          if (index < 0 || (stop && k >= atoi(stop)))
            break;
          fseek(in, offset + (long)index * (nb + 3) * 64, SEEK_SET);
        }
        auto m = buf((nb + 3) * 64);
        if (fields.count == 6) {
          int cleared = int(((simd_float4x4 *)m.contents)[2].columns[3].w);
          if (cleared != lastCleared) {
            caption = captionTexture(dev, w, ht, fields, cleared);
            lastCleared = cleared;
          }
        }
        CVPixelBufferRef pb = nil;
        CVMetalTextureRef mt = nil;
        id<MTLTexture> output = nil;
        if (interactive) {
          playback.orbit((simd_float4x4 *)m.contents);
          drawable = [playback.surface nextDrawable];
          if (!drawable)
            continue;
          output = drawable.texture;
        } else if (png) {
          auto *d =
              [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                 width:w
                                                                height:ht
                                                             mipmapped:NO];
          d.storageMode = MTLStorageModeShared;
          d.usage = MTLTextureUsageRenderTarget;
          output = [dev newTextureWithDescriptor:d];
        } else {
          while (!input.readyForMoreMediaData) {
            if (writer.status == AVAssetWriterStatusFailed)
              fail(writer.error.localizedDescription);
            usleep(1500);
          }
          if (CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool, &pb) != 0)
            fail(@"pixel pool error");
          if (CVMetalTextureCacheCreateTextureFromImage(
                  nil, cache, pb, nil, MTLPixelFormatBGRA8Unorm, w, ht, 0, &mt) != 0)
            fail(@"metal texture error");
          output = CVMetalTextureGetTexture(mt);
        }
        auto cmd = [queue commandBuffer];
        auto pass = [&](id<MTLTexture> target, id<MTLTexture> z, id<MTLRenderPipelineState> pipe) {
          auto *rp = [MTLRenderPassDescriptor renderPassDescriptor];
          auto a = rp.colorAttachments[0];
          a.texture = target;
          a.loadAction = MTLLoadActionClear;
          a.storeAction = MTLStoreActionStore;
          a.clearColor =
              pipe == sh ? MTLClearColorMake(1, 1, 1, 1) : MTLClearColorMake(.54, .56, .58, 1);
          if (z) {
            rp.depthAttachment.texture = z;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = 1.;
          }
          auto enc = [cmd renderCommandEncoderWithDescriptor:rp];
          [enc setRenderPipelineState:pipe];
          if (z) {
            [enc setDepthStencilState:depthState];
            [enc setVertexBuffer:v offset:0 atIndex:0];
            [enc setVertexBuffer:m offset:0 atIndex:1];
          }
          if (pipe != sh)
            [enc setFragmentBuffer:m offset:0 atIndex:1];
          if (pipe == main)
            [enc setFragmentTexture:shColor atIndex:0];
          if (z)
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:ni
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:idx
                     indexBufferOffset:0];
          else {
            [enc setFragmentTexture:color atIndex:0];
            [enc setFragmentTexture:depth atIndex:1];
            [enc setFragmentTexture:caption atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          }
          [enc endEncoding];
        };
        pass(shColor, shDepth, sh);
        pass(color, depth, main);
        pass(output, nil, final);
        if (interactive)
          [cmd presentDrawable:drawable];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error)
          fail(cmd.error.localizedDescription);
        if (interactive)
          continue;
        if (png) {
          vector<unsigned char> data(w * ht * 4);
          [output getBytes:data.data()
               bytesPerRow:w * 4
                fromRegion:MTLRegionMake2D(0, 0, w, ht)
               mipmapLevel:0];
          auto cs = CGColorSpaceCreateDeviceRGB();
          auto ctx = CGBitmapContextCreate(data.data(), w, ht, 8, w * 4, cs,
                                           (uint32_t)kCGImageAlphaPremultipliedFirst |
                                               (uint32_t)kCGBitmapByteOrder32Little);
          auto img = CGBitmapContextCreateImage(ctx);
          auto rep = [[NSBitmapImageRep alloc] initWithCGImage:img];
          [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:path
                                                                                  atomically:YES];
          CGImageRelease(img);
          CGContextRelease(ctx);
          CGColorSpaceRelease(cs);
          break;
        }
        if (![adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(k, fps)])
          fail(writer.error.localizedDescription);
        CFRelease(mt);
        CVPixelBufferRelease(pb);
        if (k % 240 == 239)
          fprintf(stderr, "%d/%d frames\n", k + 1, nf);
      }
    }
    if (!png && !interactive) {
      [input markAsFinished];
      dispatch_semaphore_t done = dispatch_semaphore_create(0);
      [writer finishWritingWithCompletionHandler:^{
        dispatch_semaphore_signal(done);
      }];
      dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
      if (writer.status != AVAssetWriterStatusCompleted)
        fail(writer.error.localizedDescription);
    }
    CFRelease(cache);
    fclose(in);
  }
  return 0;
}
