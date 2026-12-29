#include <metal_stdlib>
using namespace metal;
struct Vert {
  float4 p, n, c;
};
struct Vary {
  float4 pos [[position]];
  float3 world;
  float3 normal;
  float4 color;
  float rough;
};
vertex Vary vs(uint i [[vertex_id]], const device Vert *v [[buffer(0)]],
               constant float4x4 *m [[buffer(1)]]) {
  Vert a = v[i];
  float4x4 T = m[3 + uint(a.p.w)];
  float4 p = T * float4(a.p.xyz, 1);
  return {m[0] * p, p.xyz, (T * float4(a.n.xyz, 0)).xyz, a.c, a.n.w};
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
  return .836 + grain * .66 + ring * .45 + .046 * hash(float2(board, 1));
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
    occ = max(occ, a.z - tex.sample(sm, uv + dir * .009).r);
  }
  float radius = clamp(max(occ * .44, block * .38), .00055, .024);
  float shade = 0;
  float angle = hash(floor(uv * 6500.)) * 6.283;
  float2 dir = float2(cos(angle), sin(angle));
  for (int j = 0; j < 20; j++) {
    dir = float2(-.73737 * dir.x - .67549 * dir.y, .67549 * dir.x - .73737 * dir.y);
    float d = tex.sample(sm, uv + dir * radius * sqrt((j + .5) / 20.)).r;
    shade += smoothstep(-.00032, .00032, d - a.z + bias);
  }
  return shade * .05;
}
fragment float4 shadowFS(float4 pos [[position]]) { return pos.zzzz; }
float softbox(float3 r, float3 axis, float3 up, float2 size, float blur) {
  float3 f = normalize(axis), x = normalize(cross(f, up)), y = cross(x, f);
  float2 d = abs(float2(dot(x, r), dot(y, r))) / max(dot(f, r), .001) - size;
  return 1. - smoothstep(-blur, blur, max(d.x, d.y));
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
  float3 R = reflect(-V, N);
  float nv = saturate(dot(N, V));
  float sh = shadow(sm, m[1] * float4(P, 1), N, l);
  float grain = hash(floor(v.pos.xy)) - .5;
  if (tag == 1)
    base *= wood(P.xy);
  if (tag == 3)
    base *= .94 + .10 * noise(P.xy * 3000);
  float metal = tag == 2 ? .82 : 0.;
  float3 light = float3(.43, .48, .56) * (.8 + .24 * N.z) + float3(.25, .195, .13) * max(-N.z, 0.);
  light += float3(.71, .658, .558) * sh * saturate(dot(l, N));
  light += float3(.24, .23, .22) * saturate(dot(N, normalize(float3(.55, .65, .42))));
  float3 lin = pow(max(base, .0), float3(2.2));
  float3 d = lin * light;
  float3 env = mix(float3(.62, .54, .42), float3(.32, .43, .58), smoothstep(-.2, .3, R.z));
  float h1 = softbox(R, float3(-.75, -.7, 1), float3(0, 0, 1), float2(.60, .33), rough * .6);
  float h2 = softbox(R, float3(1, .26, .29), float3(0, 0, 1), float2(.17, .95), rough * .48);
  float h3 = softbox(R, float3(-.5, 1, .54), float3(0, 0, 1), float2(.83, .095), rough * .5);
  env += float3(1, .94, .87) * (5 * h1 * (.45 + .55 * sh) + 2 * h2 + 3.4 * h3);
  float3 F = mix(float3(.035), lin, metal);
  F += (1 - F) * pow(1 - nv, 5.) * (1 - .64 * rough);
  float3 color = d * (1. - metal * .9) + env * F * pow(1. - rough * .79, 2.);
  if (tag == 4)
    color += lin * 1.35;
  return half4(half3(color), 1);
}
vertex float4 full(uint id [[vertex_id]]) {
  return float4(id == 1 ? 3. : -1., id == 2 ? 3. : -1., 0., 1.);
}
fragment half4 finish(float4 frag [[position]], texture2d<half> color [[texture(0)]],
                      depth2d<float> depth [[texture(1)]], constant float4x4 *m [[buffer(1)]]) {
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
  c *= 1. - min(.68, ao * .031);
  float lum = dot(c, float3(.21, .72, .07));
  c *= (1. + .105 * lum) / (1. + .365 * lum);
  c = pow(saturate(c * 1.038), float3(1 / 2.2));
  c *= 1.005 - .138 * dot(uv - .5, uv - .5);
  c += (rnd - .5) * .004;
  return half4(half3(c), 1);
}
