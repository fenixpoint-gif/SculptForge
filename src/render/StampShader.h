// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How much of a stamped dab a place takes (core/StampPack.h: stampAt, line by line), in GLSL. Goes in front of kRuleSH (RuleShader.h), whose part 0 asks it
// when it is compiled with RULE_STAMP. Whoever uses it writes vec4 stampRow(int), a texel of StampPack::rows(), before it.
#pragma once

#include "core/Sculpt.h"
#include "core/Stencil.h"

namespace sf {

static_assert(kAlphaReach == 1.4143f && kStencilEdgeFeather == 0.04f, "written out below: change both");
inline const char* kStampSH = R"(
uniform highp usamplerBuffer uStampGrey; // StampPack::values()
float stampTexel(int i) { return float(texelFetch(uStampGrey, i).x) / 65535.0; }
float stampGrey(vec4 c, vec2 uv, bool wrap) {
    vec2 size = c.yz, x = uv * size - 0.5, f = floor(x), t = x - f;
    ivec2 n = ivec2(size), i = ivec2(f), j = i + 1;
    if (wrap) {
        i -= n * ivec2(floor(vec2(i) / size));
        j -= n * ivec2(floor(vec2(j) / size));
    } else {
        i = clamp(i, ivec2(0), n - 1);
        j = clamp(j, ivec2(0), n - 1);
    }
    int start = int(c.x) * 4096, a = start + i.y * n.x, b = start + j.y * n.x;
    return mix(mix(stampTexel(a + i.x), stampTexel(a + j.x), t.x), mix(stampTexel(b + i.x), stampTexel(b + j.x), t.x), t.y);
}
float stampThrough(int row, vec3 x, float spacing) {
    vec4 at = vec4(x, 1.0), s = stampRow(row + 3), t = stampRow(row + 4);
    float w = dot(stampRow(row + 2), at);
    if (w <= 1e-8) return 0.0;
    vec2 uv = vec2(dot(stampRow(row), at), dot(stampRow(row + 1), at)) / w;
    bool tile = s.z == 1.0 || s.z == 3.0;
    float open = 0.0;
    if (!tile) {
        vec2 inside = clamp(uv, vec2(0.0), vec2(1.0));
        if (uv != inside) {
            if (s.z < 2.0) return 0.0;
            open = smoothstep(0.0, 1.0, length((uv - inside) * vec2(t.x, 1.0)) * s.w / 0.04);
            if (open >= 1.0) return 1.0;
            uv = inside;
        }
    }
    float v;
    if (spacing > 1.5) {
        vec4 c = stampRow(int(s.x + clamp(floor(log2(spacing / 4.0)), 0.0, s.y)));
        vec2 px = 0.5 * spacing * t.yz;
        v = 4.0 * stampGrey(c, uv, tile);
        for (int i = 0; i < 8; ++i) {
            float a = float(i) * 0.785398163, b = a + 0.392699082;
            v += 2.0 * stampGrey(c, uv + 0.5 * px * vec2(cos(a), sin(a)), tile) + stampGrey(c, uv + px * vec2(cos(b), sin(b)), tile);
        }
        v /= 28.0;
    } else v = stampGrey(stampRow(int(s.x)), uv, tile);
    return mix(v, 1.0, open);
}
// `lifts`: Falloff where it is under 0 (the pattern shows hard to its edges), as a share; `power`: 2^(2 Falloff).
float stampAt(vec4 q0, vec4 q1, vec3 x, vec3 o, vec3 N, float r, float power) {
    float lifts = power < 1.0 ? min(-0.5 * log2(power), 1.0) : 0.0;
    vec3 top = q0.xyz;
    vec2 at = vec2(dot(o, cross(top, N)) * q0.w, dot(o, top) / r);
    bool shaped = q1.x >= 0.0;
    float u = clamp(1.0 - (shaped ? length(at) / 1.4143 : length(o) / r), 0.0, 1.0), g = power == 1.0 ? u : pow(u, power), f = g * g * (3.0 - 2.0 * g);
    if (shaped) {
        if (abs(at.x) > 1.0 || abs(at.y) > 1.0) return 0.0;
        vec4 c = stampRow(int(q1.x));
        vec2 uv = vec2(at.x * 0.5 + 0.5, 0.5 - at.y * 0.5);
        float down = floor(c.w / 256.0), across = c.w - 256.0 * down;
        if (across > 1.0 || down > 1.0) uv = vec2(fract(uv.x * across), 1.0 - fract((1.0 - uv.y) * down));
        f = (f + (1.0 - f) * lifts) * stampGrey(c, uv, false);
    }
    return f > 0.0 && q1.y >= 0.0 ? f * stampThrough(int(q1.y), x, q1.z) : f;
}
)";

} // namespace sf
