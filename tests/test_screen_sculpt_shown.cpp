// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// No stroke on the picture is ever unshown: whatever brush it is, and whatever rule its dabs bring, either the card's shaders take every one of its dabs, or
// the processor, which then has its picture, moves the pixels under it. The app picks between the two by ScreenSculpt::onCard() alone (App::screenFirstByProcessor).
#include "TestHarness.h"

#include "core/BrushAlpha.h"
#include "core/ScreenAlpha.h"
#include "core/ScreenSculpt.h"
#include "core/Sculpt.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace sf;

namespace {

constexpr int kSize = 200;

// What the pen sees of a stroke: by whom it is moved, and by how much.
struct Shown {
    bool card = false;
    size_t dabs = 0, refused = 0; // the card's: how many there were, how many it has no formula for
    float most = 0.0f;            // the processor's: the farthest a pixel went, in pixels
    bool any() const { return card ? dabs > 0 && refused == 0 : most > 0.05f; }
};

Shown stroke(BrushType brush, std::shared_ptr<const ScreenSculpt::Rule> rule, bool invert) {
    ScreenSculpt::View v;
    v.view = glm::lookAt(glm::vec3(0.0f, 0.0f, 3.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)), v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f), v.width = v.height = kSize;
    std::vector<float> depth(size_t(kSize) * kSize); // waves, so that a brush that levels or gathers has something to do
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x) {
            const glm::vec4 c = v.proj * glm::vec4(0.0f, 0.0f, -3.0f + 0.03f * std::sin(float(x) * 0.25f) * std::cos(float(y) * 0.2f), 1.0f);
            depth[size_t(y) * kSize + size_t(x)] = c.z / c.w * 0.5f + 0.5f;
        }
    Shown out;
    out.card = ScreenSculpt::onCard(brush, rule.get());
    ScreenSculpt pic;
    CHECK(pic.begin(v, depth));
    if (out.card) pic.roam();
    for (int k = 0; k < 6; ++k) {
        ScreenSculpt::Dab d;
        d.x = 80.5f + 6.0f * float(k), d.y = 100.5f, d.radius = 40.0f, d.strength = 0.6f, d.brush = brush, d.rule = rule, d.invert = invert;
        CHECK(pic.dab(d));
    }
    const ScreenSculpt::News news = pic.takeNews();
    out.dabs = news.dabs.size();
    std::array<glm::vec4, 5> five;
    for (const ScreenSculpt::OnMesh& d : news.dabs) out.refused += !ScreenSculpt::packed(d, five);
    for (const float m : pic.moved()) out.most = std::max(out.most, std::abs(m));
    return out;
}

struct Brought {
    const char* name;
    std::shared_ptr<const ScreenSculpt::Rule> rule;
};

// EVERY rule that a dab can bring stands here (those of a brush are found by themselves, ScreenSculpt::ruleOf).
std::vector<Brought> brought() {
    Image img;
    img.width = img.height = 32;
    img.rgba.assign(size_t(32) * 32 * 4, 255);
    const auto alpha = std::make_shared<const BrushAlpha>(BrushAlpha::fromImage(img, "white"));
    ScreenSculpt::Dab d;
    d.radius = 40.0f;
    shapeDab(d, {alpha, glm::vec3(0.0f, 1.0f, 0.0f), 1.0f, nullptr, glm::mat4(1.0f), 1.0f}, float(kSize));
    return {{"a stamp", d.rule}};
}

} // namespace

TEST(screen_sculpt_no_stroke_is_unshown) {
    int card = 0, processor = 0;
    const auto look = [&](const std::string& name, BrushType brush, const std::shared_ptr<const ScreenSculpt::Rule>& rule) {
        for (const bool invert : {false, true}) {
            const Shown s = stroke(brush, rule, invert);
            std::printf("  %s%s: %s, %zu dabs (%zu it has no formula for), farthest pixel %.2f\n", name.c_str(), invert ? " inverted" : "", s.card ? "the card" : "the processor", s.dabs, s.refused, double(s.most));
            CHECK(s.any());
            ++(s.card ? card : processor);
        }
    };
    for (int b = 0; b < int(BrushType::Count); ++b)
        if (ScreenSculpt::takes(BrushType(b))) look(brushName(BrushType(b)), BrushType(b), nullptr);
    for (const Brought& r : brought()) {
        CHECK(r.rule != nullptr);
        CHECK(ScreenSculpt::takes(BrushType::Standard, r.rule.get())); // (it says how far it moves a point)
        look(r.name, BrushType::Standard, r.rule);
    }
    CHECK(card >= 14 && processor >= 2);

    // The check itself: a rule that moves nothing the picture shows is found, and one that says nothing is refused.
    struct Still : ScreenSculpt::Rule {
        glm::vec3 offset(const ScreenSculpt::OnMesh&, const ScreenSculpt::Point&) const override { return glm::vec3(0.0f); }
    };
    const auto still = std::make_shared<const Still>();
    CHECK(!stroke(BrushType::Standard, still, false).any());
    CHECK(!ScreenSculpt::takes(BrushType::Standard, still.get()));
}
