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
        const float done = glm::dot(x - from, k.areaNormal);
        if (!(k.sign * (target - done) > 0.0f)) return glm::vec3(0.0f);
        return k.areaNormal * (target - done);
    }
};

} // namespace

const ScreenSculpt::Rule& layerRule() {
    static const Layer rule;
    return rule;
}

} // namespace sf
