// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/ScreenSculptRecipe.h"

#include "core/ScreenAlpha.h"
#include "core/Sculpt.h"
#include "core/Symmetry.h"

#include <algorithm>
#include <cmath>
#include <functional>

namespace sf {

namespace {

struct RecipeRule final : ScreenSculpt::Rule {
    BrushRecipe recipe;
    float edge = 1.0f, exponent = 1.0f;
    std::function<float(const glm::vec3&)> pattern; // at a place counted in brush radii
    ScreenAlpha shape;                              // shaped(): this dab's alpha

    explicit RecipeRule(const BrushRecipe& r) : recipe(r) {
        normals = r.frontFacesOnly; // which points face away is asked of the surface as the dabs before left it, as on the mesh
        edge = std::max(0.05f, 1.0f - r.hardness * 0.95f);
        exponent = 1.0f + r.tipSharpness * 5.0f;
        if (r.pattern != BrushRecipe::Pattern::None && r.patternAmount > 0.0f)
            pattern = microPatternTexture(int(r.pattern), r.patternScale, r.patternAmount, 1.0f, SymCopy{});
    }

    // The tip's weight at a place, without pattern and alpha: what dabRecipeSingle sums the plane under the dab with.
    float tipAt(const PlaneKernel& k, const glm::vec3& x) const {
        float t = std::clamp((1.0f - glm::distance(x, k.center) / k.r) / edge, 0.0f, 1.0f);
        if (k.focal != 0.0f) t = std::pow(t, std::exp2(2.0f * std::clamp(k.focal, -1.0f, 1.0f)));
        float w = t * t * (3.0f - 2.0f * t);
        if (exponent != 1.0f) w = std::pow(w, exponent);
        if (shape.shaped() && k.focal < 0.0f) w += (1.0f - w) * std::min(-k.focal, 1.0f); // (alphaFalloff's)
        return w;
    }

    // What a point moves by (dabRecipeSingle's weights_): the tip, pattern and alpha. `apart`: the points' spacing in the alpha's radii.
    float weightAt(const PlaneKernel& k, const glm::vec3& x, float apart) const {
        float w = tipAt(k, x);
        if (pattern && w > 0.0f) w *= pattern(x / k.r);
        if (shape.shaped() && w > 0.0f) { // (as the brush on the mesh: the alpha lies on the view's plane, not the surface's)
            glm::vec3 up = shape.up - k.viewDir * glm::dot(shape.up, k.viewDir);
            up = glm::length(up) > 1e-6f ? glm::normalize(up) : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec3 right = glm::cross(up, -k.viewDir), o = x - k.center;
            w *= shape.alpha->sample(glm::dot(o, right) / (k.r * std::clamp(shape.width, 0.1f, 1.0f)), glm::dot(o, up) / k.r, apart);
        }
        return w;
    }

    // The plane under a recipe's dab is weighed by its own tip, not by the round falloff (the picture has only the latter), and as on the mesh
    // without pattern and alpha: with them the plane leans with the stamp on folds.
    void onPlane(ScreenSculpt::OnMesh& d, const Sample& sample) const override {
        PlaneKernel& k = d.kernel;
        if (shape.shaped()) { // as many points under it as the mesh has there
            size_t under = 0;
            for (size_t i = 0; i < sample.places.size(); ++i)
                if (const glm::vec3 o = sample.places[i] - k.center; glm::dot(o, o) < d.reach() * d.reach()) under += sample.stands(i);
            d.own.x = BrushAlpha::footprintOf(std::max<size_t>(under, 1), kAlphaReach);
        }
        glm::dvec3 normal(0.0), center(0.0);
        double all = 0.0;
        for (size_t i = 0; i < sample.places.size(); ++i) {
            if (recipe.frontFacesOnly && glm::dot(sample.normals[i], k.viewDir) > 0.0f) continue;
            const float w = tipAt(k, sample.places[i]);
            if (!(w > 0.0f)) continue;
            normal += glm::dvec3(sample.normals[i]) * double(w), center += glm::dvec3(sample.places[i]) * double(w), all += w;
        }
        if (all > 0.0) PlaneKernel::frameFromSums(normal, center, all, k.viewDir, k.areaNormal, k.areaCenter);
    }

    // How far one dab takes a point, at most: the depth, and its share of the way to the plane from anywhere under the tip.
    bool says() const override { return true; }
    float most(const ScreenSculpt::OnMesh& d, float) const override {
        const PlaneKernel& k = d.kernel;
        float far = std::abs(recipe.depth) * 0.12f * k.r * k.s * d.share;
        if (recipe.plane == BrushRecipe::Plane::None) return far;
        const float pull = std::clamp(recipe.planeAmount * (recipe.plane == BrushRecipe::Plane::Clay ? clayPull(k.s) : k.s), 0.0f, 1.0f);
        return far + (1.0f - std::pow(1.0f - pull, d.share)) * (reach * k.r + glm::distance(k.center, k.areaCenter) + 0.06f * k.r * k.s);
    }

    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
        const PlaneKernel& k = d.kernel;
        if (recipe.frontFacesOnly && glm::dot(p.normal, k.viewDir) > 0.0f) return glm::vec3(0.0f);
        const float w = weightAt(k, p.x, d.own.x);
        if (!(w > 0.0f)) return glm::vec3(0.0f);
        glm::vec3 dir = k.areaNormal;
        if (recipe.direction == BrushRecipe::Direction::View) dir = -k.viewDir;
        else if (recipe.direction == BrushRecipe::Direction::Stroke) dir = k.strokeDir;
        glm::vec3 by = dir * (k.sign * recipe.depth * 0.12f * k.r * k.s * w * d.share);

        // Invert swaps Scrape and Fill. The pull toward a plane is per whole dab: a share of one goes that share of the way, compounded.
        BrushRecipe::Plane plane = recipe.plane;
        if (k.invert && plane == BrushRecipe::Plane::Scrape) plane = BrushRecipe::Plane::Fill;
        else if (k.invert && plane == BrushRecipe::Plane::Fill) plane = BrushRecipe::Plane::Scrape;
        if (plane == BrushRecipe::Plane::None) return by;
        const auto way = [&](float whole) {
            const float a = std::clamp(whole, 0.0f, 1.0f);
            return d.share == 1.0f ? a : 1.0f - std::pow(1.0f - a, d.share);
        };
        const glm::vec3 n = k.areaNormal;
        if (plane == BrushRecipe::Plane::Clay) {
            float less;
            const glm::vec3 at = PlaneKernel::clayPlaneAt(k.areaCenter, n, k.center, k.sign, k.r * 0.06f * k.s, less);
            const float h = glm::dot(p.x - at, n);
            if (k.sign * h < 0.0f) by -= n * (h * way(w * recipe.planeAmount * clayPull(k.s) * less));
            return by;
        }
        const float h = glm::dot(p.x - k.areaCenter, n);
        if ((plane == BrushRecipe::Plane::Fill && h >= 0.0f) || (plane == BrushRecipe::Plane::Scrape && h <= 0.0f)) return by;
        return by - n * (h * way(w * recipe.planeAmount * k.s));
    }
};

} // namespace

std::shared_ptr<const ScreenSculpt::Rule> screenRecipeRule(const BrushRecipe& r, const ScreenAlpha* shape) {
    if (r.pinch != 0.0f || r.drag > 0.0f || r.smooth > 0.0f || r.cavityMask != 0.0f || r.planeLock || r.crispEdge ||
        r.connectedOnly || r.viewFalloff || r.direction == BrushRecipe::Direction::Inflate)
        return nullptr;
    auto rule = std::make_shared<RecipeRule>(r);
    if (shape && shape->shaped()) rule->shape = *shape, rule->reach = shape->reach();
    return rule;
}

} // namespace sf
