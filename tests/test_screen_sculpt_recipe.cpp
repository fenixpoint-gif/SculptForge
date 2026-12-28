// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A recipe brush on the picture (core/ScreenSculptRecipe.h) against the same recipe on the mesh dab by dab.
#include "TestHarness.h"

#include "core/BVH.h"
#include "core/Primitives.h"
#include "core/ScreenAlpha.h"
#include "core/ScreenSculptRecipe.h"
#include "core/Sculpt.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstdio>
#include <string>

using namespace sf;

namespace {

constexpr int kSize = 400;
constexpr float kRadius = 0.2f;

// Folds (0: level ground), seen at `tilt` degrees without perspective; one stroke across them, today's way and on the picture.
void compare(const char* name, float folds, float tilt, float strength, bool invert) {
    BrushRecipe recipe;
    bool found = false;
    for (const BrushRecipe& r : builtinBrushRecipes())
        if (r.name == name) recipe = r, found = true;
    CHECK(found);
    Mesh mesh = makePlane(400, 2.0f);
    const glm::vec3 n = mesh.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    for (glm::vec3& p : mesh.positions) p += n * (folds * std::sin(glm::dot(p, side) * 28.0f));
    mesh.recomputeAllNormals();

    ScreenSculpt::View v;
    const float a = glm::radians(tilt);
    const glm::vec3 eye = (n * std::cos(a) + up * std::sin(a)) * 3.0f, look = -glm::normalize(eye);
    v.view = glm::lookAt(eye, glm::vec3(0.0f), side);
    v.proj = glm::ortho(-0.8f, 0.8f, -0.8f, 0.8f, 0.1f, 10.0f);
    v.width = v.height = kSize;
    BVH tree;
    tree.build(mesh);
    std::vector<float> depth(size_t(kSize) * kSize, 1.0f);
    const glm::mat4 vp = v.proj * v.view, back = glm::inverse(vp);
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x) {
            const glm::vec4 c = back * glm::vec4((float(x) + 0.5f) / kSize * 2.0f - 1.0f, (float(y) + 0.5f) / kSize * 2.0f - 1.0f, -1.0f, 1.0f);
            const glm::vec3 from = glm::vec3(c) / c.w;
            RayHit hit;
            if (!tree.raycast(mesh, from, look, hit)) continue;
            const glm::vec4 at = vp * glm::vec4(from + look * hit.t, 1.0f);
            depth[size_t(y) * kSize + size_t(x)] = at.z / at.w * 0.5f + 0.5f;
        }

    Mesh today = mesh;
    BVH mine;
    mine.build(today);
    Sculptor by;
    CHECK(by.beginStroke(today, "Sculpt"));
    ScreenSculpt pic;
    CHECK(pic.begin(v, depth));
    ScreenAlpha shape;
    if (!recipe.alpha.empty()) { // the alpha the brush starts with, its top at the top of the view
        BrushAlpha a;
        CHECK(BrushAlpha::builtin(recipe.alpha, a));
        shape.alpha = std::make_shared<const BrushAlpha>(std::move(a));
        shape.up = glm::normalize(glm::vec3(glm::inverse(v.view)[1]));
    }
    const auto rule = screenRecipeRule(recipe, &shape);
    CHECK(rule != nullptr);
    glm::vec3 last(0.0f);
    bool first = true;
    for (float t = -0.3f; t <= 0.3f; t += kRadius * 0.15f) {
        RayHit hit;
        const glm::vec3 from = side * t + eye;
        if (!tree.raycast(mesh, from, look, hit)) continue;
        const glm::vec4 c = vp * glm::vec4(from + look * hit.t, 1.0f);
        DabParams p;
        RayHit now; // today's dab goes where the pen meets the surface as it is by then
        CHECK(mine.raycast(today, from, look, now));
        p.center = from + look * now.t, p.viewDir = look, p.radius = kRadius, p.strength = strength, p.invert = invert;
        p.alpha = shape.alpha.get(), p.alphaUp = shape.up;
        p.strokeDelta = first ? glm::vec3(0.0f) : p.center - last;
        last = p.center, first = false;
        by.dabRecipe(today, mine, recipe, p, Symmetry{false, false, false});
        ScreenSculpt::Dab d;
        d.x = (c.x / c.w * 0.5f + 0.5f) * kSize, d.y = (c.y / c.w * 0.5f + 0.5f) * kSize;
        d.radius = kRadius * v.proj[1][1] * 0.5f * kSize, d.strength = strength, d.invert = invert, d.rule = rule;
        CHECK(pic.dab(d));
    }
    by.endStroke();
    ScreenSculpt::Scratch scratch;
    // the rule's word for how far a dab takes a point, held at every point under every dab
    size_t over = 0;
    for (const ScreenSculpt::OnMesh& d : pic.onMesh(&mesh, &scratch)) {
        const float most = d.rule->most(d, 0.0f) * 1.001f + 1e-7f;
        for (const glm::vec3& x : mesh.positions) {
            if (glm::distance(x, d.kernel.center) > d.reach()) continue;
            ScreenSculpt::Point at;
            at.x = at.from = x, at.normal = n;
            over += glm::length(d.rule->offset(d, at)) > most;
        }
    }
    CHECK(over == 0);
    std::vector<uint32_t> points;
    std::vector<glm::vec3> moves, way(mesh.vertexCount(), glm::vec3(0.0f));
    pic.lay(mesh, scratch, points, moves);
    CHECK(pic.beyond() == 0);
    for (size_t i = 0; i < points.size(); ++i) way[points[i]] = moves[i];
    float top = 0.0f, ours = 0.0f, apart = 0.0f;
    for (size_t i = 0; i < way.size(); ++i) {
        const glm::vec3 there = today.positions[i] - mesh.positions[i];
        top = std::max(top, glm::length(there)), ours = std::max(ours, glm::length(way[i])), apart = std::max(apart, glm::distance(way[i], there));
    }
    std::printf("  %s folds %.2f tilt %.0f I%.0f%s: today %.5f high, ours %.5f, at most %.5f apart\n", name, double(folds), double(tilt), double(strength * 100), invert ? " carve" : "",
                double(top), double(ours), double(apart));
    CHECK(top > 0.0f);
    CHECK(std::abs(ours - top) < 0.08f * top);
    CHECK(apart < 0.15f * top);
}

void cells(const char* name, float folds) {
    for (const float tilt : {0.0f, 45.0f})
        for (const float strength : {0.25f, 0.5f, 1.0f}) compare(name, folds, tilt, strength, false);
}

} // namespace

// Stone Carve: depth with a pattern.
TEST(screen_sculpt_recipe_depth_and_pattern_as_on_the_mesh) {
    cells("Stone Carve", 0.0f);
    cells("Stone Carve", 0.03f);
}
// The ones the app hands to the picture, by name: a recipe that joins or leaves them does so on purpose.
TEST(screen_sculpt_recipe_the_ones_taken) {
    std::string taken;
    for (const BrushRecipe& r : builtinBrushRecipes())
        if (screenRecipeRule(r)) taken += r.name + ";";
    std::printf("  taken: %s\n", taken.c_str());
    for (const char* name : {"Plane Cutter;", "Bevel Scrape;", "Stud Row;", "Scale Mail;", "Dragon Scales;", "Stone Carve;", "Eroded Stone;"}) CHECK(taken.find(name) != std::string::npos);
}
// Held points (a mask) and points that aren't there (hidden, covered) don't move; the rest move as without them.
TEST(screen_sculpt_recipe_leaves_held_and_hidden_points) {
    Mesh mesh = makePlane(200, 2.0f);
    const glm::vec3 n = mesh.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    ScreenSculpt::View v;
    v.view = glm::lookAt(n * 3.0f, glm::vec3(0.0f), side);
    v.proj = glm::ortho(-0.8f, 0.8f, -0.8f, 0.8f, 0.1f, 10.0f);
    v.width = v.height = kSize;
    const glm::vec4 c = v.proj * v.view * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    const std::vector<float> depth(size_t(kSize) * kSize, c.z / c.w * 0.5f + 0.5f);
    for (const BrushRecipe& r : builtinBrushRecipes()) {
        const auto rule = screenRecipeRule(r);
        if (!rule) continue;
        std::vector<float> weights(mesh.vertexCount(), 1.0f);
        for (size_t i = 0; i < weights.size(); ++i) {
            const float x = glm::dot(mesh.positions[i], side);
            if (x < -0.05f) weights[i] = 0.0f;
            else if (x < 0.0f) weights[i] = -1.0f;
        }
        ScreenSculpt pic;
        CHECK(pic.begin(v, depth));
        for (float x = 150.0f; x <= 250.0f; x += 10.0f) {
            ScreenSculpt::Dab d;
            d.x = x, d.y = 200.0f, d.radius = 50.0f, d.strength = 0.5f, d.rule = rule;
            CHECK(pic.dab(d));
        }
        ScreenSculpt::Scratch scratch;
        scratch.weights = weights;
        std::vector<uint32_t> points;
        std::vector<glm::vec3> moves;
        pic.lay(mesh, scratch, points, moves);
        for (size_t i = 0; i < points.size(); ++i) CHECK(weights[points[i]] > 0.0f || glm::length(moves[i]) == 0.0f);
    }
}
// A plane needs ground that isn't flat to do anything.
TEST(screen_sculpt_recipe_scrape_as_on_the_mesh) { cells("Plane Cutter", 0.03f); }

// The recipes that wait for nothing but their alpha, by brush: flat and leaning, folds, Intensity 50.
TEST(screen_sculpt_recipe_alpha_as_on_the_mesh) {
    size_t n = 0;
    for (const BrushRecipe& r : builtinBrushRecipes())
        if (!r.alpha.empty() && screenRecipeRule(r)) {
            compare(r.name.c_str(), 0.03f, 45.0f, 0.5f, false);
            ++n;
        }
    std::printf("  %zu recipes with an alpha\n", n);
    CHECK(n > 0);
}

TEST(screen_sculpt_recipe_refuses_what_it_cannot_do) {
    for (const BrushRecipe& r : builtinBrushRecipes())
        if (r.smooth > 0.0f || r.pinch != 0.0f || r.drag > 0.0f || r.jitter > 0.0f || r.direction == BrushRecipe::Direction::Inflate)
            CHECK(screenRecipeRule(r) == nullptr);
}

// What the pen shows before it lifts (the processor moves a recipe's picture), and two strokes drawn before the first is on the mesh come out as the
// ones that waited (ScreenSculpt::again).
TEST(screen_sculpt_recipe_shows_under_the_pen_and_waits_for_nothing) {
    const Mesh ball = makeIcosphere(7);
    ScreenSculpt::View v;
    v.view = glm::lookAt(glm::vec3(0.0f, 0.0f, 6.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)), v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 20.0f);
    v.width = v.height = kSize;
    const auto by = [](const Mesh& m, const BVH& tree) {
        return ScreenSculpt::Cast([&](const glm::vec3& from, const glm::vec3& way, glm::vec3& at) {
            RayHit hit;
            if (!tree.raycast(m, from, way, hit)) return false;
            at = hit.position;
            return true;
        });
    };
    const auto cast = [&](const Mesh& m) {
        BVH tree;
        tree.build(m);
        return ScreenSculpt::castDepth(v, {0, 0, kSize, kSize}, by(m, tree));
    };
    const auto lay = [](ScreenSculpt& pic, Mesh& m) {
        ScreenSculpt::Scratch scratch;
        std::vector<uint32_t> points;
        std::vector<glm::vec3> moves;
        pic.lay(m, scratch, points, moves);
        CHECK(!points.empty());
        for (size_t i = 0; i < points.size(); ++i) m.positions[points[i]] += moves[i];
        m.recomputeAllNormals();
    };
    for (const char* name : {"Stone Carve", "Plane Cutter", "Rivet Row"}) {
        BrushRecipe recipe;
        for (const BrushRecipe& r : builtinBrushRecipes())
            if (r.name == name) recipe = r;
        ScreenAlpha shape;
        if (!recipe.alpha.empty()) {
            BrushAlpha a;
            CHECK(BrushAlpha::builtin(recipe.alpha, a));
            shape.alpha = std::make_shared<const BrushAlpha>(std::move(a));
        }
        ScreenSculpt::Dab d;
        d.radius = 40.0f, d.strength = 0.8f, d.rule = screenRecipeRule(recipe, &shape);
        CHECK(d.rule != nullptr);
        const glm::vec2 ways[2][2] = {{{150.0f, 180.0f}, {250.0f, 210.0f}}, {{200.0f, 150.0f}, {210.0f, 260.0f}}};
        const auto press = [&](int k) {
            ScreenSculpt::Dab p = d;
            p.x = ways[k][0].x, p.y = ways[k][0].y;
            return ScreenSculpt::Press{4, p, {}, false, {}, {}, {}};
        };
        const auto draw = [&](ScreenSculpt& pic, int k) {
            const std::vector<float> was(pic.moved().begin(), pic.moved().end());
            for (int i = 0; i <= 25; ++i) {
                const glm::vec2 at = glm::mix(ways[k][0], ways[k][1], float(i) / 25.0f);
                ScreenSculpt::Dab one = d;
                one.x = at.x, one.y = at.y, one.share = glm::distance(ways[k][0], ways[k][1]) / 25.0f / (0.3f * d.radius);
                pic.pen(one);
                pic.takeChanged();
                if (i == 6) CHECK(!std::equal(was.begin(), was.end(), pic.moved().begin())); // (a quarter of the way, the pen still down)
            }
            pic.lift();
        };
        Mesh waited = ball;
        for (int k = 0; k < 2; ++k) {
            ScreenSculpt pic;
            CHECK(pic.begin(v, cast(waited)));
            pic.ground(waited, press(k));
            draw(pic, k);
            lay(pic, waited);
        }
        ScreenSculpt first, second, anew;
        CHECK(first.begin(v, cast(ball)));
        first.ground(ball, press(0));
        draw(first, 0);
        second.beginOn(first);
        draw(second, 1);
        Mesh redone = ball;
        lay(first, redone);
        BVH tree;
        tree.build(redone);
        CHECK(second.crosses());
        CHECK(second.again(anew, redone, press(1), by(redone, tree)) == ScreenSculpt::Again::Done);
        lay(anew, redone);
        float far = 0.0f, off = 0.0f;
        for (size_t i = 0; i < ball.positions.size(); ++i)
            far = std::max(far, glm::distance(waited.positions[i], ball.positions[i])), off = std::max(off, glm::distance(waited.positions[i], redone.positions[i]));
        std::printf("  %s: two strokes before the first is laid, %.6f of the height off the ones that waited\n", name, double(off / far));
        CHECK(off < 1e-3f * far);
    }
}
