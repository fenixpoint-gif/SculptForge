// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
// Clay Block on the picture: as BrushType::ClayBlock in Sculpt.cpp (without an alpha, which the picture doesn't carry).
#include "core/ScreenRules.h"

#include "core/Sculpt.h"

#include <algorithm>
#include <cmath>

namespace sf {
namespace {

struct ClayBlock final : ScreenSculpt::Rule {
    ClayBlock() {
        reach = 1.3f;   // (the square tip's corners)
        upright = true; // (only along the plane's normal)
    }
    // It pulls to a plane beside the dab's middle, as today's brush does, so a point can go farther than the dab reaches: the point's own way from the
    // middle, the middle's from the plane's centre, the plane's lift and, on a thin sheet, the far wall's shift.
    bool says() const override { return true; }
    float most(const ScreenSculpt::OnMesh& d, float) const override {
        const PlaneKernel& k = d.kernel;
        const float off = std::abs(glm::dot(k.center - k.areaCenter, k.areaNormal));
        return (d.reach() + off + k.r * 0.08f * k.s + d.farBehind) * clayPull(k.s) * d.share;
    }
    // The tip's top: the dab's "up" in the plane.
    static glm::vec3 top(const ScreenSculpt::OnMesh& d) {
        const glm::vec3 n = d.kernel.areaNormal;
        glm::vec3 up = PlaneKernel::flat(d.up, n);
        if (glm::length(up) < 1e-6f) up = PlaneKernel::flat(std::abs(n.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), n);
        return glm::normalize(up);
    }
    static glm::vec3 raised(const PlaneKernel& k) { return k.areaCenter + k.areaNormal * (k.sign * k.r * 0.08f * k.s); }
    bool card(const ScreenSculpt::OnMesh& d, std::array<glm::vec4, 8>& out, StampPack&, size_t) const override { // (ruleClayBlock in render/RuleShader.h)
        const PlaneKernel& k = d.kernel;
        out[2] = glm::vec4(raised(k), clayPull(k.s));
        out[4].z = -k.sign;
        out[5] = glm::vec4(top(d), 0.0f);
        out[6] = glm::vec4(std::clamp(k.focal, -1.0f, 1.0f), 0.0f, 0.0f, 0.0f);
        out[7].x = kPartClayBlock;
        return true;
    }
    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
        const PlaneKernel& k = d.kernel;
        const glm::vec3 x = p.x;
        const glm::vec3 n = k.areaNormal;
        const glm::vec3 up = top(d);
        const glm::vec3 right = glm::cross(up, n), o = x - k.center;
        // A square tip with rounded corners and a flat top.
        const float cheb = std::max(std::abs(glm::dot(o, right)), std::abs(glm::dot(o, up))) / k.r;
        const float corner = std::clamp((1.3f - glm::length(o) / k.r) / 0.3f, 0.0f, 1.0f);
        const float edge = std::clamp((1.0f - cheb) / 0.35f, 0.0f, 1.0f);
        float w = edge * edge * (3.0f - 2.0f * edge) * corner;
        if (k.focal < 0.0f) w = std::pow(w, std::exp2(2.0f * std::max(k.focal, -1.0f))); // (harder edges)
        else if (k.focal > 0.0f) {                                                     // (toward a soft round point)
            const float f = std::min(k.focal, 1.0f);
            w *= 1.0f - f + f * brushFalloff(glm::length(o), k.r * 1.3f, f);
        }
        const glm::vec3 plane = raised(k);
        // On a thin sheet a far wall's height is taken from that much further forward, as Clay's is: or the pull would bring both walls onto one.
        glm::vec3 at = x;
        if (d.farBehind > 0.0f) {
            const float facing = glm::dot(p.normal, n);
            const float t = k.sign < 0.0f ? std::clamp((0.3f - facing) / 0.3f, 0.0f, 1.0f) : facing < 0.0f ? 1.0f : 0.0f;
            at += n * (d.farBehind * t * t * (3.0f - 2.0f * t));
        }
        const float h = glm::dot(at - plane, n);
        if (!(k.sign * h < 0.0f)) return glm::vec3(0.0f);
        // The share of the pull, as PlaneKernel's Clay has it: the plane rises with the surface from dab to dab, so what builds goes with the number
        // of dabs times their pull. (What is left of the gap multiplying, 1 - (1 - pull)^share, built 3.4 times too high at a strong pull.)
        return -n * (h * w * clayPull(k.s) * d.share);
    }
};

} // namespace

const ScreenSculpt::Rule& clayBlockRule() {
    static const ClayBlock rule;
    return rule;
}

} // namespace sf
