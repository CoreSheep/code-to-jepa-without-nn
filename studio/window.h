#import <QuartzCore/QuartzCore.h>
#import <simd/simd.h>
#include <algorithm>
#include <cmath>

struct Playback {
  NSWindow *window = nil;
  CAMetalLayer *surface = nil;
  double start = 0, pos = 0;
  bool paused = false;
  float yaw = 0, pitch = 0, zoom = 1;

  void open(id<MTLDevice> device, unsigned width, unsigned height) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp finishLaunching];
    auto screen = NSScreen.mainScreen.visibleFrame;
    double w = std::min(1248., std::min(screen.size.width * .86, screen.size.height * 1.41));
    window =
        [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, w, w * 9 / 16)
                                    styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                              NSWindowStyleMaskResizable
                                      backing:NSBackingStoreBuffered
                                        defer:NO];
    window.releasedWhenClosed = NO;
    window.contentAspectRatio = NSMakeSize(16, 9);
    window.title = @"Trinkle  /  Metal     ·     Drag to orbit     Scroll to zoom     Space to pause  "
                   @"   ← → Step     R Reset     Esc Close";
    surface = [CAMetalLayer layer];
    surface.device = device;
    surface.pixelFormat = MTLPixelFormatBGRA8Unorm;
    window.contentView.wantsLayer = YES;
    window.contentView.layer = surface;
    surface.drawableSize = CGSizeMake(width, height);
    [window center];
    [window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    start = CACurrentMediaTime();
  }

  int tick(int fps, int count) {
    double now = CACurrentMediaTime();
    if (!paused)
      pos = fmod(pos + (now - start) * fps, count);
    start = now;
    while (NSEvent *ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:nil
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES]) {
      if (ev.type == NSEventTypeKeyDown) {
        switch (ev.keyCode) {
        case 53:
          return -1;
        case 49:
          paused = !paused;
          break;
        case 123:
        case 124:
          paused = true;
          pos = fmod(floor(pos) + (ev.keyCode == 123 ? -1 : 1) + count, count);
          break;
        case 15:
          yaw = pitch = 0;
          zoom = 1;
          pos = 0;
          break;
        default:
          [NSApp sendEvent:ev];
        }
      } else if (ev.type == NSEventTypeLeftMouseDragged) {
        yaw += ev.deltaX * .008;
        pitch = std::clamp(pitch + float(ev.deltaY * .008), -1.1f, 1.1f);
      } else if (ev.type == NSEventTypeScrollWheel) {
        zoom = std::clamp(zoom * expf(float(ev.scrollingDeltaY * .015)), .4f, 3.8f);
      } else
        [NSApp sendEvent:ev];
    }
    return window.visible ? (int)pos : -1;
  }
  void orbit(simd_float4x4 *m) {
    auto center = m[2].columns[2];
    auto eye = m[2].columns[0];
    simd_float3 delta = eye.xyz - center.xyz;
    auto right = simd_normalize(simd_cross((simd_float3){0, 0, 1}, delta));
    auto rotation = simd_matrix4x4(
        simd_mul(simd_quaternion(yaw, (simd_float3){0, 0, 1}), simd_quaternion(pitch, right)));
    auto turn = matrix_identity_float4x4;
    turn.columns[3] = (simd_float4){center.x, center.y, center.z, 1};
    auto world = simd_mul(simd_mul(turn, rotation), simd_inverse(turn));
    simd_float4 pos = simd_mul(world, (simd_float4){eye.x, eye.y, eye.z, 1});
    m[2].columns[0] = (simd_float4){pos.x, pos.y, pos.z, eye.w};
    auto crop = matrix_identity_float4x4;
    crop.columns[0].x = crop.columns[1].y = zoom;
    m[0] = simd_mul(simd_mul(crop, m[0]), simd_inverse(world));
  }
};
