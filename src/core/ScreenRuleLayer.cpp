// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
// Layer on the picture: a point rises to the stroke's height x falloff once; later dabs add only what is missing.
#include "core/ScreenRules.h"

#include "core/Sculpt.h"

#include <cmath>

namespace sf {
namespace {

struct Layer final : ScreenSculpt::Rule {
    Layer() {
        remembers = true; // (p.note: how high the point has risen, today's layerDone_)
        weighs = true;    // (a height: a masked point goes to a share of it, not there by shares of each step)
        goes = 0.16f;     // (from the height 0.08 r one way to the same the other way, at full strength: most() below says it for the dab's own)
    }
    float most(const ScreenSculpt::OnMesh& d, float) const override {
        return 0.16f * d.kernel.s * d.kernel.r; // (the pen's ray widens its boxes by this at every dab: no wider than need be)
    }
    bool card(const ScreenSculpt::OnMesh& d, std::array<glm::vec4, 8>& out, StampPack&, size_t) const override { // (ruleLayer in render/RuleShader.h)
        const PlaneKernel& k = d.kernel;
        out[6] = glm::vec4(k.sign * k.r * 0.08f * k.s, 0.0f, 0.0f, 0.0f);
        out[7].x = kPartLayer;
        return true;
    }
    float inAll(const ScreenSculpt::OnMesh& d) const override { return 0.08f * d.kernel.s * d.kernel.r; } // (the height: no point ever goes past it)
    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
        const PlaneKernel& k = d.kernel;
        const float f = brushFalloff(glm::length(p.x - k.center), k.r, k.focal);
        const float target = k.sign * k.r * 0.08f * k.s * f * p.weight; // (a height, not a step: the dab's share doesn't count)
        // As today's brush: what a point has risen keeps the direction its first dab gave it, and only a higher ask moves it on. A pixel of the
        // picture keeps no note and moves along its line of sight: there the height is what of the way lies along the normal.
        const bool pixel = p.index == ScreenSculpt::kNoPoint;
        const glm::vec3 way = p.x - p.from;
        const float done = pixel ? glm::dot(way, k.areaNormal) : p.note;
        if (!(std::abs(target) > std::abs(done))) return glm::vec3(0.0f);
        // The first direction is read off the way the point has gone. Today's brush takes it from the first dab that reaches the point, which is at
        // the falloff's edge and moves it next to nothing: read any way that is well above a float's step. A shorter one says nothing: the normal of now.
        const float len = glm::length(way);
        const glm::vec3 dir = pixel || !(len > 1e-5f * k.r) ? k.areaNormal : way * (std::copysign(1.0f, done) / len);
        if (!pixel) p.note = target;
        return dir * (target - done);
    }
};

} // namespace

const ScreenSculpt::Rule& layerRule() {
    static const Layer rule;
    return rule;
}

} // namespace sf
