// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// core/StampPack.h: what the card is given for a stamped dab says the same as the alpha and the Stencil themselves (core/ScreenAlpha.h), place by place.
#include "TestHarness.h"

#include "core/StampPack.h"
#include "core/Sculpt.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstdio>

using namespace sf;

namespace {

Image checks(int w, int h) {
    Image img;
    img.width = w, img.height = h, img.rgba.resize(size_t(w) * size_t(h) * 4);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = img.rgba.data() + (size_t(y) * size_t(w) + size_t(x)) * 4;
            p[0] = uint8_t(x * 255 / w), p[1] = (x / 8 + y / 8) % 2 ? 230 : 20, p[2] = uint8_t(y * 255 / h), p[3] = uint8_t(128 + x % 128);
        }
    return img;
}

// The farthest the two are apart over a dab, and how much of it there is at all (a row of noughts would agree too).
void agrees(const char* what, ScreenAlpha shape, float focal, float points, float stencilEach, bool wrongWidth = false) {
    ScreenSculpt::OnMesh d;
    d.kernel.type = BrushType::Standard, d.kernel.center = {0.1f, -0.05f, 0.2f}, d.kernel.r = 0.4f, d.kernel.focal = focal;
    d.kernel.areaNormal = glm::normalize(glm::vec3(0.3f, 0.2f, 1.0f));
    shape.up = glm::normalize(glm::vec3(0.5f, 1.0f, 0.1f));
    shape.viewProj = glm::perspective(0.8f, 1.5f, 0.1f, 10.0f) * glm::lookAt(glm::vec3(0.3f, 0.2f, 3.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    shape.canvasAspect = 1.5f;
    d.own = shape.lie(d.kernel.areaNormal, points);
    StampPack pack;
    StampPack::Two two;
    CHECK(pack.add(d, shape, stencilEach, size_t(1) << 27, two));
    const size_t rows = pack.rows().size(), values = pack.values().size();
    StampPack::Two again;
    CHECK(pack.add(d, shape, stencilEach, size_t(1) << 27, again));
    CHECK(pack.rows().size() == rows && pack.values().size() == values && again == two); // (each pattern once)
    if (wrongWidth) two[0].w *= 1.05f;
    float apart = 0.0f, most = 0.0f;
    size_t seen = 0;
    const float reach = d.kernel.r * shape.reach() * 1.05f;
    for (int i = 0; i < 40000; ++i) {
        const float a = float(i) * 2.39996323f, far = reach * std::sqrt(float(i) / 40000.0f);
        const glm::vec3 o(far * std::cos(a), far * std::sin(a), 0.1f * std::sin(7.0f * a) * d.kernel.r), x = d.kernel.center + o;
        float want = shape.shaped() ? shape.stamp(d.own, d.kernel.areaNormal, o, d.kernel.r, focal) : brushFalloff(glm::length(o), d.kernel.r, focal);
        if (want > 0.0f && shape.stencil) want *= shape.through(x, d.own.w * stencilEach);
        const float got = stampAt(pack, two, x, o, d.kernel.areaNormal, d.kernel.r, focal);
        apart = std::max(apart, std::abs(got - want)), most = std::max(most, want), seen += want > 0.01f;
    }
    std::printf("%s: apart %.5f, highest %.2f, %zu of 40000 places, %zu values, %zu rows\n", what, double(apart), double(most), seen, values, rows);
    CHECK(most > 0.2f && seen > 4000);
    if (wrongWidth) CHECK(apart > 0.05f);
    else CHECK(apart < 0.001f); // (of a dab 20 pixels high: 0.02)
}

std::shared_ptr<const BrushAlpha> named(const char* name, int tileX = 1, int tileY = 1) {
    BrushAlpha a;
    CHECK(BrushAlpha::builtin(name, a));
    a.tileX = tileX, a.tileY = tileY;
    return std::make_shared<BrushAlpha>(std::move(a));
}

std::shared_ptr<const Stencil> held(bool tile, bool outside, bool invert, float angle) {
    auto s = std::make_shared<Stencil>();
    s->set(checks(1200, 800), "checks", "");
    s->size = 0.3f, s->center = {0.55f, 0.5f}, s->angle = angle, s->tile = tile, s->outsideSculpts = outside, s->invert = invert;
    return s;
}

ScreenAlpha shape(std::shared_ptr<const BrushAlpha> alpha, std::shared_ptr<const Stencil> stencil = nullptr, float width = 1.0f) {
    ScreenAlpha s;
    s.alpha = std::move(alpha), s.stencil = std::move(stencil), s.width = width;
    return s;
}

} // namespace

TEST(stamp_pack_an_alpha_says_the_same) {
    for (const float focal : {0.0f, -1.0f, -0.4f, 0.6f}) agrees("scales", shape(named("scales")), focal, 20000.0f, 0.0f);
    agrees("narrow", shape(named("square"), nullptr, 0.4f), 0.0f, 20000.0f, 0.0f);
    agrees("tiled", shape(named("scales", 3, 2)), -0.5f, 20000.0f, 0.0f);
}
TEST(stamp_pack_the_stencil_says_the_same) {
    for (const float each : {0.0f, 200.0f, 2000.0f}) { // (point by point; a disc from the image; from a level of it)
        agrees("stencil", shape(nullptr, held(false, true, false, 0.4f)), 0.0f, 20000.0f, each);
        agrees("stencil, nothing outside", shape(nullptr, held(false, false, true, -0.7f)), 0.0f, 20000.0f, each);
        agrees("stencil tiled, with an alpha", shape(named("scales"), held(true, true, false, 0.2f)), 0.0f, 20000.0f, each);
    }
}
TEST(stamp_pack_a_wrong_width_shows) { agrees("wrong on purpose", shape(named("scales")), 0.0f, 20000.0f, 0.0f, true); }
