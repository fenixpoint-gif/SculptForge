// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A dab on the picture (core/ScreenSculpt.h) shaped by an alpha, by the Stencil, or by both: they take the round falloff's place, as in
// Sculptor::dabSingle. Each dab brings its own, for its alpha (a pool), its turn (jitter, Roll) and its width can differ from the last one's.
#pragma once

#include "core/BrushAlpha.h"
#include "core/ScreenSculpt.h"
#include "core/Stencil.h"

#include <memory>

namespace sf {

struct ScreenAlpha {
    std::shared_ptr<const BrushAlpha> alpha; // null or empty: round
    glm::vec3 up{0.0f, 1.0f, 0.0f};          // where the alpha's top points, in the mesh's space (DabParams::alphaUp)
    float width = 1.0f;                      // DabParams::alphaWidth
    std::shared_ptr<const Stencil> stencil;  // null: none
    glm::mat4 viewProj{1.0f};                // the Stencil's view, from the mesh's space, and its canvas's width / height
    float canvasAspect = 1.0f;

    bool shaped() const { return alpha && !alpha->empty(); }
    float reach() const; // of the radius: an alpha fills its square to the corners
    // Whether kernel brush `brush` can take one here, with the Stencil in it or not. (A brush with a formula of its own weighs it there, with the two below.)
    static bool takes(BrushType brush, bool stencil);
    // The dab as it lies on a plane with this normal, and how many points it finds under it: a finer pattern than those can show is averaged.
    glm::vec4 lie(const glm::vec3& normal, float points) const;
    // `lying`: lie()'s. The alpha at `o` from the dab's middle, by itself and with the falloff an alpha has; what the Stencil lets through at `x`,
    // read for points `apart` of its pixels from each other.
    float at(const glm::vec4& lying, const glm::vec3& normal, const glm::vec3& o, float r) const { return read(lying, normal, o, r, false, 0.0f); }
    float stamp(const glm::vec4& lying, const glm::vec3& normal, const glm::vec3& o, float r, float focal) const { return read(lying, normal, o, r, true, focal); }
    float through(const glm::vec3& x, float apart) const;

private:
    float read(const glm::vec4& lying, const glm::vec3& normal, const glm::vec3& o, float r, bool falloff, float focal) const;
};

// `d` (its place, size and brush set; `height` the picture's, in pixels) with this shape: d.rule.
void shapeDab(ScreenSculpt::Dab& d, ScreenAlpha shape, float height);

} // namespace sf
