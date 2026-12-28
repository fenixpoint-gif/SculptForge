// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Brushes with a rule of their own (ScreenSculpt::Rule) on the graphics card. A rule names its part here (Rule::card) and gives its dab's numbers; the part says one
// thing only: how far the dab moves one place, as Rule::offset does. Everything else is the same for all: the surface's two directions go by how that move
// differs a step to either side, a mirror image goes from where its dab went from, and dabNext's callers don't know which brush it is.
// The truth is Rule::offset itself: tests/test_rule_shader.cpp runs every rule's text beside it. After kDabSH and, for a stamp, kStampSH.
#pragma once

namespace sf {

// A dab: packed()'s five, then the rule's: q0 (a direction, which a mirror image turns over; a number), q1 (numbers), q2 (the part, the step to either side,
// farBehind, free). `f1`, `f2` and `from`: as the stroke began.
inline const char* kRuleSH = R"(
struct RuleDab { vec4 a, b, p, s, e, q0, q1, q2; };
struct RulePlace { vec3 at, from, normal; };
float ruleRound(float away, float r, float power) { // brushFalloff
    float u = clamp(1.0 - away / r, 0.0, 1.0), g = power == 1.0 ? u : pow(u, power);
    return g * g * (3.0 - 2.0 * g);
}
// PlaneKernel::offsetWith by a share f, times the dab's own; a thin sheet's far wall as OnMesh::heightAt has it.
vec3 ruleKernel(RuleDab d, RulePlace p, float f) {
    vec3 N = d.b.xyz, S = d.s.xyz, o = p.at - d.a.xyz;
    float h = dot(p.at - d.p.xyz, N), pull = 0.0;
    if (d.q2.z > 0.0) {
        float facing = dot(p.normal, N), t = d.e.z > 0.0 ? clamp((0.3 - facing) / 0.3, 0.0, 1.0) : facing < 0.0 ? 1.0 : 0.0; // (e.z is over 0 where Clay carves)
        h += d.q2.z * t * t * (3.0 - 2.0 * t);
    }
    if (d.p.w != 0.0 && !(d.e.z * h < 0.0)) pull = (d.e.w > 0.0 ? d.p.w * f : min(sqrt(f) * d.p.w, 1.0)) * abs(d.e.w);
    vec3 q = N * dot(o, N) - o;
    q -= S * dot(q, S);
    return N * (d.b.w * (d.e.y == 1.0 ? f : d.e.y == 2.0 ? f * f : f * f * f * f) - h * pull) + q * (d.s.w * f);
}
// 0, an alpha, the Stencil, Roll: the brush's own formula by the stamp's share. q0, q1: StampPack::Two.
#ifdef RULE_STAMP
vec3 ruleStamp(RuleDab d, RulePlace p) { return ruleKernel(d, p, stampAt(d.q0, d.q1, p.at, p.at - d.a.xyz, d.b.xyz, d.a.w, d.e.x)); }
#endif
// 1, Inflate: along the place's own normal, or all along the dab's (q1.y, a packed grid). q1.x: sign s r .05 share.
vec3 ruleInflate(RuleDab d, RulePlace p) { return (d.q1.y > 0.0 ? d.b.xyz : p.normal) * (d.q1.x * ruleRound(distance(p.at, d.a.xyz), d.a.w, d.e.x)); }
// 2, Layer: up to a height over where the stroke found it, q1.x: sign s r .08; what is there already doesn't add up.
vec3 ruleLayer(RuleDab d, RulePlace p) {
    float to = d.q1.x * ruleRound(distance(p.at, d.a.xyz), d.a.w, d.e.x), done = dot(p.at - p.from, d.b.xyz);
    return abs(to) > abs(done) ? d.b.xyz * (to - done) : vec3(0.0);
}
// 3, Clay Block: Clay's pull (packed()'s numbers, its own plane) under a square tip. q0: its top; q1.x: Falloff.
vec3 ruleClayBlock(RuleDab d, RulePlace p) {
    vec3 o = p.at - d.a.xyz;
    float r = d.a.w, away = length(o), cheb = max(abs(dot(o, cross(d.q0.xyz, d.b.xyz))), abs(dot(o, d.q0.xyz))) / r;
    float edge = clamp((1.0 - cheb) / 0.35, 0.0, 1.0), w = edge * edge * (3.0 - 2.0 * edge) * clamp((1.3 - away / r) / 0.3, 0.0, 1.0);
    if (d.q1.x < 0.0) w = pow(w, d.e.x);
    else if (d.q1.x > 0.0) w *= 1.0 - d.q1.x + d.q1.x * ruleRound(away, 1.3 * r, d.e.x);
    return ruleKernel(d, p, w);
}
vec3 ruleBy(RuleDab d, RulePlace p) {
    int part = int(d.q2.x);
#ifdef RULE_STAMP
    if (part == 0) return ruleStamp(d, p);
#endif
    if (part == 1) return ruleInflate(d, p);
    if (part == 2) return ruleLayer(d, p);
    if (part == 3) return ruleClayBlock(d, p);
    return vec3(0.0);
}
// How the move differs along t, a direction on the surface (t0: as the stroke began); the normal is taken as the same there, as OnMesh::take does.
vec3 ruleTurn(RuleDab d, RulePlace p, vec3 t, vec3 t0) {
    float far = length(t);
    if (!(far > 0.0)) return vec3(0.0);
    float step = d.q2.y / far;
    return (ruleBy(d, RulePlace(p.at + t * step, p.from + t0 * step, p.normal)) - ruleBy(d, RulePlace(p.at - t * step, p.from - t0 * step, p.normal))) / (2.0 * step);
}
// As dabMove. `outward`: 1, or -1 where t1 x t2 points into the model.
bool ruleMove(inout vec3 at, inout vec3 t1, inout vec3 t2, vec3 from, vec3 f1, vec3 f2, float outward, RuleDab d) {
    vec3 n = cross(t1, t2);
    float len = length(n);
    RulePlace p = RulePlace(at, from, len > 0.0 ? n * (outward / len) : d.b.xyz);
    vec3 by = ruleBy(d, p), a1 = ruleTurn(d, p, t1, f1), a2 = ruleTurn(d, p, t2, f2);
    if (by == vec3(0.0) && a1 == vec3(0.0) && a2 == vec3(0.0)) return false;
    at += by;
    t1 += a1;
    t2 += a2;
    return true;
}
)";

} // namespace sf
