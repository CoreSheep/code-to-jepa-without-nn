#import <AppKit/AppKit.h>
#import <Metal/Metal.h>

// Rasterize once at the output resolution. Coordinates use a 1920 x 1080 layout.
static id<MTLTexture> captionTexture(id<MTLDevice> device, unsigned w, unsigned h,
                                     NSArray *fields, int cleared = -1) {
  auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                 width:w
                                                                height:h
                                                             mipmapped:NO];
  desc.storageMode = MTLStorageModeShared;
  desc.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
  auto space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  auto ctx = CGBitmapContextCreate(nullptr, w, h, 8, w * 4, space,
                                   (uint32_t)kCGImageAlphaPremultipliedFirst |
                                       (uint32_t)kCGBitmapByteOrder32Little);
  CGColorSpaceRelease(space);
  CGContextClearRect(ctx, CGRectMake(0, 0, w, h));
  CGContextScaleCTM(ctx, w / 1920., h / 1080.);
  if (fields.count >= 3) {
    [NSGraphicsContext saveGraphicsState];
    NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithCGContext:ctx
                                                                               flipped:NO];
    auto mint = [NSColor colorWithSRGBRed:.77 green:1. blue:.58 alpha:1];
    auto white = NSColor.whiteColor;
    auto shadow = [NSShadow new];
    shadow.shadowColor = [NSColor colorWithWhite:0 alpha:.48];
    shadow.shadowBlurRadius = 4;
    shadow.shadowOffset = NSMakeSize(0, -1);
    auto label = [&](NSString *s, double x, double cy, double size, NSColor *color,
                     bool right = false, bool digits = false) {
      auto font = digits ? [NSFont monospacedDigitSystemFontOfSize:size weight:NSFontWeightBold]
                         : [NSFont systemFontOfSize:size weight:NSFontWeightSemibold];
      NSDictionary *attrs = @{
        NSFontAttributeName : font,
        NSForegroundColorAttributeName : color,
        NSShadowAttributeName : shadow
      };
      auto bounds = [s sizeWithAttributes:attrs];
      [s drawAtPoint:NSMakePoint(x - (right ? bounds.width : 0), 1080 - cy - bounds.height / 2)
          withAttributes:attrs];
    };
    label(fields[0], 62, 79, 61, mint, false, true);
    [[white colorWithAlphaComponent:.52] setFill];
    NSRectFill(NSMakeRect(164, 978, 2, 46));
    label(fields[1], 193, 80, 43, white);
    [mint setFill];
    [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(65, 57, 14, 14)] fill];
    label(@"No neural networks   /   No gradient descent", 96, 1015, 27, white);
    if (fields.count >= 4) {
      label(fields[3], 1575, 1015, 26, white, true, true);
      [[white colorWithAlphaComponent:.48] setFill];
      NSRectFill(NSMakeRect(1606, 50, 2, 30));
    }
    label(fields[2], 1856, 1015, 29, mint, true);
    if (fields.count == 6 && cleared >= 0) {
      if ([fields[4] length]) {
        label(@"Held-out clear rate", 1856, 78, 26, white, true);
        label(fields[4], 1856, 126, 36, mint, true, true);
      }
      label(@"All 7 policies", 1856, 242, 26, white, true);
      label(fields[5], 1856, 290, 36, white, true, true);
      label(@"Bricks cleared", 1856, 435, 26, white, true);
      label([NSString stringWithFormat:@"%d / 108", cleared], 1856, 498, 49,
            cleared == 108 ? mint : white, true, true);
    }
    [NSGraphicsContext restoreGraphicsState];
  }
  [texture replaceRegion:MTLRegionMake2D(0, 0, w, h)
             mipmapLevel:0
               withBytes:CGBitmapContextGetData(ctx)
             bytesPerRow:w * 4];
  CGContextRelease(ctx);
  return texture;
}
