// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
// Layer on the picture: a point rises to the stroke's height x falloff once; later dabs add only what is missing.
// What it has risen already is read off where it was before the stroke.
#include "core/ScreenRules.h"

#include "core/Sculpt.h"

#include <cmath>

namespace sf {
namespace {

struct Layer final : ScreenSculpt::Rule {
    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const glm::vec3& x, const glm::vec3& from) const override {
        const PlaneKernel& k = d.kernel;
        const float f = brushFalloff(glm::length(x - k.center), k.r, k.focal);
        const float target = k.sign * k.r * 0.08f * k.s * f; // (a height, not a step: the dab's share doesn't count)
        // As today's brush: what a point has risen keeps the direction its first dab gave it, and only a higher ask moves it on. On the mesh that
        // is the whole way from where it lay. In the picture a point moves along its line of sight: there the height is the part along the normal.
        const glm::vec3 way = x - from;
        const float len = glm::length(way), seen = glm::dot(way, k.viewDir), along = glm::dot(way, k.areaNormal);
        const bool picture = seen * seen > 0.99f * len * len; // (within 6 degrees of the sight, where the two agree anyway)
        const float done = picture ? along : std::copysign(len, along);
        if (!(std::abs(target) > std::abs(done))) return glm::vec3(0.0f);
        const glm::vec3 dir = picture || done == 0.0f ? k.areaNormal : way / done;
        return dir * (target - done);
    }
};

} // namespace

const ScreenSculpt::Rule& layerRule() {
    static const Layer rule;
    return rule;
}

} // namespace sf
