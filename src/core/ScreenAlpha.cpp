// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/ScreenAlpha.h"

#include "core/Sculpt.h"
#include "core/StampPack.h"
#include "core/ThreadPool.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace sf {

namespace {

constexpr float kPi = 3.14159265f;

glm::vec3 upOn(const glm::vec3& up, const glm::vec3& normal) { // (dabSingle's)
    const auto flat = [&](const glm::vec3& v) { return v - normal * glm::dot(v, normal); };
    glm::vec3 u = flat(up);
    if (glm::length(u) < 1e-6f) u = flat(std::abs(normal.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0));
    return glm::normalize(u);
}

struct Shaped final : ScreenSculpt::Rule {
    ScreenAlpha shape;
    float pixels = 1.0f;     // the dab's reach on the picture
    float stencilEach = 0.0f; // the Stencil's pixels in that reach

    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
        const PlaneKernel& k = d.kernel;
        glm::vec3 o = p.x - k.center;
        if (!shape.shaped() && !shape.stencil) // (as startWanted there: with an alpha or the Stencil a dab weighs by where the point is)
            if (const float t = k.byStart(p.from); t > 0.0f) o += (p.from - p.x) * t;
        const glm::vec4 lying = d.own.w > 0.0f ? d.own : shape.lie(k.areaNormal, kPi * pixels * pixels); // (on the picture its points are the pixels)
        float f;
        if (shape.shaped()) f = shape.stamp(lying, k.areaNormal, o, k.r, k.focal);
        else if (const float far = glm::length(o); far < k.r) f = brushFalloff(far, k.r, k.focal);
        else return glm::vec3(0.0f);
        if (f > 0.0f && shape.stencil) f *= shape.through(p.x, lying.w * stencilEach);
        return f > 0.0f ? k.offsetWith(d.heightAt(p), f) * d.share : glm::vec3(0.0f);
    }
    bool card(const ScreenSculpt::OnMesh& d, std::array<glm::vec4, 8>& out, StampPack& pack, size_t most) const override {
        if ((!shape.shaped() && !shape.stencil) || !(d.own.w > 0.0f)) return false; // (round: the brush's own formula has it)
        StampPack::Two two;
        if (!pack.add(d, shape, stencilEach, most, two)) return false;
        out[5] = two[0], out[6] = two[1], out[7].x = kPartStamp, out[7].y = two[1].w;
        if (!(d.kernel.type == BrushType::Clay || d.kernel.type == BrushType::Flatten || (d.kernel.type == BrushType::Trim && d.kernel.sign < 0.0f))) out[7].z = 0.0f; // (OnMesh::heightAt)
        return true;
    }
    void onPlane(ScreenSculpt::OnMesh& d, const Sample& s) const override {
        constexpr size_t kPart = 1 << 15;
        const float most = d.reach() * d.reach();
        std::vector<size_t> parts((s.places.size() + kPart - 1) / kPart, 0); // the mesh's points under it
        poolFor(s.places.size(), [&](size_t from, size_t to) {
            size_t in = 0;
            for (size_t i = from; i < to; ++i) {
                const glm::vec3 o = s.places[i] - d.kernel.center;
                if (glm::dot(o, o) < most) in += s.stands(i);
            }
            parts[from / kPart] += in;
        }, kPart);
        const size_t in = std::accumulate(parts.begin(), parts.end(), size_t(0));
        d.own = shape.lie(d.kernel.areaNormal, float(std::max<size_t>(in, 1)));
    }
};

} // namespace

float ScreenAlpha::reach() const { return shaped() ? kAlphaReach : 1.0f; }

// Clay under the Stencil stays with the mesh: at a rim it lies up to 0.24 of its height beside the brush there (99 of 100 points; today's half a pixel over: 0.03).
bool ScreenAlpha::takes(BrushType brush, bool stencil) { return ScreenSculpt::takes(brush) && !ScreenSculpt::ruleOf(brush) && !(stencil && brush == BrushType::Clay); }

glm::vec4 ScreenAlpha::lie(const glm::vec3& normal, float points) const { return glm::vec4(upOn(up, normal), std::sqrt(kPi / std::max(points, 1.0f))); }

float ScreenAlpha::read(const glm::vec4& lying, const glm::vec3& normal, const glm::vec3& o, float r, bool falloff, float focal) const {
    const glm::vec3 top(lying), right = glm::cross(top, normal);
    const float u = glm::dot(o, right) / (r * std::clamp(width, 0.1f, 1.0f)), v = glm::dot(o, top) / r, apart = lying.w * kAlphaReach;
    return falloff ? alpha->stamp(u, v, focal, apart) : alpha->sample(u, v, apart);
}

float ScreenAlpha::through(const glm::vec3& x, float apart) const {
    StencilView view;
    view.stencil = stencil.get(), view.viewProj = viewProj, view.canvasAspect = canvasAspect, view.spacing = apart;
    return view.weight(x);
}

void shapeDab(ScreenSculpt::Dab& d, ScreenAlpha shape, float height) {
    auto rule = std::make_shared<Shaped>();
    if (shape.stencil && !shape.stencil->active()) shape.stencil = nullptr;
    rule->reach = shape.reach(), rule->partly = true;
    rule->pixels = std::max(d.radius, 1.0f) * rule->reach;
    if (shape.stencil && shape.stencil->size > 0.0f && height > 0.0f) rule->stencilEach = rule->pixels / height / shape.stencil->size * float(shape.stencil->image->height); // (StencilView::setSpacing)
    rule->shape = std::move(shape);
    d.rule = std::move(rule);
}

} // namespace sf
