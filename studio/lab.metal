#include <metal_stdlib>
using namespace metal;
struct Vert {
  float4 p, n, c;
};
struct Vary {
  float4 pos [[position]];
  float3 world;
  float3 object;
  float3 normal;
  float4 color;
  float rough;
};
vertex Vary vs(uint i [[vertex_id]], const device Vert *v [[buffer(0)]],
               constant float4x4 *m [[buffer(1)]]) {
  Vert a = v[i];
  float4x4 T = m[3 + uint(a.p.w)];
  float4 p = T * float4(a.p.xyz, 1);
  return {m[0] * p, p.xyz, a.p.xyz, (T * float4(a.n.xyz, 0)).xyz, a.c, a.n.w};
}
vertex float4 shadowVS(uint i [[vertex_id]], const device Vert *v [[buffer(0)]],
                       constant float4x4 *m [[buffer(1)]]) {
  float4 a = v[i].p;
  return m[1] * m[3 + uint(a.w)] * float4(a.xyz, 1);
}
float hash(float2 p) {
  float3 p3 = fract(float3(p.xyx) * float3(.1031, .1030, .0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float noise(float2 p) {
  float2 a = floor(p), f = fract(p);
  f = f * f * (3 - 2 * f);
  return mix(mix(hash(a), hash(a + float2(1, 0)), f.x),
             mix(hash(a + float2(0, 1)), hash(a + 1), f.x), f.y);
}
float wood(float2 p) {
  p += 2;
  float board = floor(p.y * 8);
  p.x += hash(float2(board, 5)) * 3;
  float n = noise(p * float2(2, 15)) * .0038 + noise(p * float2(8, 62)) * .00095;
  p.y += n;
  float grain = noise(p * float2(4, 170)) * .16 + noise(p * float2(16, 820)) * .115 +
                noise(p * float2(54, 4120)) * .098;
  float ring = sin(850 * p.y + 7 * noise(p * float2(3, 60))) * .019;
  return .745 + grain * 1.08 + ring * .81 + .046 * hash(float2(board, 1));
}
float shadow(texture2d<float> tex, float4 a, float3 normal, float3 l) {
  constexpr sampler sm(coord::normalized, filter::linear, address::clamp_to_edge);
  float2 uv = a.xy * float2(.5, -.5) + .5;
  if (any(abs(a.xy) > .999))
    return 1.;
  float bias = .00014 + .00029 * (1. - saturate(dot(normal, l)));
  float block = a.z - tex.sample(sm, uv).r;
  float occ = 0.;
  for (int i = 0; i < 8; i++) {
    float2 dir = float2(cos(.785398 * i), sin(.785398 * i));
    occ = max(occ, a.z - tex.sample(sm, uv + dir * .037).r);
  }
  float radius = clamp(max(occ * .73, block * .71), .00055, .042);
  float shade = 0;
  float angle = hash(floor(uv * 6500.)) * 6.283;
  float2 dir = float2(cos(angle), sin(angle));
  for (int j = 0; j < 32; j++) {
    dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
    float d = tex.sample(sm, uv + dir * radius * sqrt((j + .5) / 32.)).r;
    shade += smoothstep(-.00032, .00032, d - a.z + bias);
  }
  return shade / 32.;
}
fragment float4 shadowFS(float4 pos [[position]]) { return pos.zzzz; }
float softbox(float3 r, float3 axis, float3 up, float2 size, float blur) {
  float3 f = normalize(axis), x = normalize(cross(f, up)), y = cross(x, f);
  float2 d = abs(float2(dot(x, r), dot(y, r))) / max(dot(f, r), .001) - size;
  return 1. - smoothstep(-blur, blur, max(d.x, d.y));
}
// Procedural lighting rig. All light integration happens in linear RGB.
float3 studio(float3 R, float rough, float visible) {
  float3 up = float3(0, 0, 1);
  float3 env = mix(float3(.39, .28, .18), float3(.085, .123, .164), smoothstep(-.35, .04, R.z));
  float blur = rough * rough * .95 + .045;
  float key = softbox(R, float3(-.75, -.7, 1), up, float2(.67, .37), blur);
  float strip = softbox(R, float3(1, .26, .29), up, float2(.13, .96), blur * .67);
  float rim = softbox(R, float3(-.5, 1, .54), up, float2(.86, .10), blur);
  float bounce = softbox(R, float3(.26, -1, -.28), up, float2(.72, .18), blur);
  return env + float3(1, .89, .76) * (7.2 * key * (.26 + .74 * visible) + 1.2 * bounce) +
         float3(.64, .81, 1.) * (5.2 * strip + 5.9 * rim);
}
fragment half4 surface(Vary v [[stage_in]], constant float4x4 *m [[buffer(1)]],
                       texture2d<float> sm [[texture(0)]]) {
  float3 P = v.world, N = normalize(v.normal), V = normalize(m[2][0].xyz - P);
  if (dot(V, N) < 0)
    N = -N;
  float3 l = normalize(float3(-.57, -.39, 1));
  float3 base = v.color.xyz;
  float rough = v.rough;
  float tag = v.color.w;
  float3 p = v.object;
  float fine = noise(float2(p.x + p.z, p.y - p.z) * 2300) - .5;
  float sh = shadow(sm, m[1] * float4(P, 1), N, l);
  if (tag == 1) {
    float w = wood(P.xy);
    base *= w + fine * .037;
    rough += .47 * (w - .96);
    N = normalize(N + float3(fine * .017, (w - .98) * .31, 0));
  }
  if (tag == 3 || tag == 5) {
    float2 grid = (p.xy + float2(-p.z, p.z)) * 12600;
    float weave = sin(grid.x) * sin(grid.y);
    base *= .98 + fine * .21 + weave * .052;
    rough += fine * .11;
  }
  if (tag == 2) {
    float scratch = noise(float2(p.x * 115, p.z * 8600 + p.y * 164)) - .5;
    base *= 1 + scratch * .076;
    rough += .12 * scratch;
  }
  rough = clamp(rough + .035 * fine, .10, .95);
  float3 R = reflect(-V, N);
  float nv = saturate(dot(N, V));
  float metal = tag == 2 ? .90 : 0.;
  float3 lin = pow(max(base, .0), float3(2.2));
  float3 f0 = mix(float3(tag == 5 ? .022 : .038), lin, metal);
  float3 F = f0 + (1 - f0) * pow(1 - nv, 5.) * (1 - .66 * rough);
  float3 fill =
      float3(.235, .30, .40) * (.81 + .29 * N.z) + float3(.31, .185, .092) * max(-N.z, 0.);
  float3 rim = normalize(float3(.6, .9, .42));
  float3 light = fill + float3(.29, .375, .47) * saturate(dot(N, rim));
  float nl = saturate(dot(N, l));
  light += float3(1.13, .934, .73) * sh * nl;
  float3 d = lin * light * (1 - F) * (1 - metal);
  float3 reflected = studio(R, rough, sh) * F * pow(1. - rough * .77, 2.);
  // Wide GGX highlight from the key and a cool edge light from behind.
  float nh = saturate(dot(N, normalize(l + V)));
  float alpha2 = pow(.38 + rough * .36, 4.);
  float denom = nh * nh * (alpha2 - 1.) + 1.;
  float ggx = alpha2 / (3.14159 * denom * denom);
  reflected += f0 * ggx * sh * nl * .34;
  reflected += float3(.36, .54, .79) * pow(1. - nv, 3.) * saturate(dot(N, rim));
  float3 color = d + reflected;
  if (tag == 4)
    color += lin * 1.72;
  if (tag == 6)
    color += lin * 3.1;
  return half4(half3(color), 1);
}
vertex float4 full(uint id [[vertex_id]]) {
  return float4(id == 1 ? 3. : -1., id == 2 ? 3. : -1., 0., 1.);
}
fragment half4 finish(float4 frag [[position]], texture2d<half> color [[texture(0)]],
                      depth2d<float> depth [[texture(1)]], texture2d<half> lettering [[texture(2)]],
                      constant float4x4 *m [[buffer(1)]]) {
  constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
  float2 dim = float2(color.get_width(), color.get_height()), uv = frag.xy / dim;
  float3 c = float3(color.sample(s, uv).rgb);
  float n = m[2][0].w;
  float f = m[2][1].w;
  float z = n * f / (f - depth.sample(s, uv) * (f - n));
  float ao = 0;
  float2 dir = float2(1, 0);
  float rnd = hash(floor(frag.xy));
  float a = rnd * 6.283;
  dir = float2(cos(a), sin(a));
  for (int i = 0; i < 20; i++) {
    dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
    float t = (float(i) + rnd) / 20.;
    float r = (.001 + t * t * .037) * m[2][1].x / z;
    float2 off = dir * float2(dim.y / dim.x, 1) * r;
    float z1 = n * f / (f - depth.sample(s, uv + off) * (f - n));
    float z2 = n * f / (f - depth.sample(s, uv - off) * (f - n));
    float q = max((.001 + t * t * .037) * .4, .0007);
    float d1 = z - z1, d2 = z - z2;
    float a1 = clamp(d1 / q, -1., 1.) * (1. - smoothstep(.017, .09, abs(d1)));
    float a2 = clamp(d2 / q, -1., 1.) * (1. - smoothstep(.017, .09, abs(d2)));
    ao += saturate(a1 + a2 - .04);
  }
  // Focus the working volume. Reject samples in front of the current
  // surface to avoid a halo where the fingers cross the distant background.
  constexpr sampler bilinear(coord::normalized, filter::linear, address::clamp_to_edge);
  float focus = distance(m[2][0].xyz, m[2][2].xyz);
  float blur = smoothstep(.115, .72, abs(z - focus) / max(.001, z)) * m[2][3].z;
  float radius = blur * dim.y * (z < focus ? .0032 : .014);
  if (radius > .42) {
    float3 accum = c;
    float weights = 1.;
    for (int i = 0; i < 34; i++) {
      dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
      float2 coord = uv + dir * (radius * sqrt((i + rnd) / 34.)) / dim;
      float sampleZ = n * f / (f - depth.sample(s, coord) * (f - n));
      float weight = smoothstep(-.12, -.018, (sampleZ - z) / focus);
      accum += float3(color.sample(bilinear, coord).rgb) * weight;
      weights += weight;
    }
    c = accum / weights;
  } else {
    // Smooth only high-contrast edges along their local tangent.
    float2 px = 1. / dim;
    float3 y = float3(.213, .715, .072);
    float l = dot(c, y);
    float left = dot(float3(color.sample(s, uv - float2(px.x, 0)).rgb), y);
    float right = dot(float3(color.sample(s, uv + float2(px.x, 0)).rgb), y);
    float up = dot(float3(color.sample(s, uv - float2(0, px.y)).rgb), y);
    float down = dot(float3(color.sample(s, uv + float2(0, px.y)).rgb), y);
    float2 edge = float2(down - up, left - right);
    float contrast = length(edge);
    if (contrast > max(.038, .17 * l)) {
      float2 offset = px * edge * (.72 / contrast);
      c = mix(c,
              float3(color.sample(bilinear, uv - offset).rgb +
                     color.sample(bilinear, uv + offset).rgb) *
                  .5,
              .67);
    }
  }
  c *= 1. - min(.73, ao * .04) * (1. - .52 * blur);
  // A gradual shoulder on bright ceramic and metal, with cooler shadows.
  float lum = dot(c, float3(.21, .72, .07));
  float3 film = c * (1.125 + .23 * lum) / (1. + .65 * lum);
  film += float3(.0011, .0022, .0038) * exp(-9. * lum);
  c = pow(saturate(film), float3(1. / 2.2));
  c *= 1.005 - .26 * dot(uv - .5, uv - .5);
  c += (rnd - .5) * .006;
  if (m[2][3].x > 0.) {
    // Separate title and measurements from the scene without covering the workspace.
    float top = (1. - smoothstep(-.06, .22, uv.y)) * (1. - smoothstep(.19, .62, uv.x));
    float bottom = smoothstep(.82, 1.02, uv.y);
    c = mix(c, float3(.026, .039, .055), .78 * max(top, bottom));
    float4 ink = float4(lettering.sample(s, uv));
    c = c * (1. - ink.a) + ink.rgb;
    if (uv.y > .9965)
      c = uv.x < m[2][3].y ? float3(.77, 1., .58) : c * .62;
  }
  return half4(half3(c), 1);
}
