// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A recipe brush on the picture (core/ScreenSculptRecipe.h) against the same recipe on the mesh dab by dab.
#include "TestHarness.h"

#include "core/BVH.h"
#include "core/Primitives.h"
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
    const auto rule = screenRecipeRule(recipe);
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

TEST(screen_sculpt_recipe_refuses_what_it_cannot_do) {
    for (const BrushRecipe& r : builtinBrushRecipes())
        if (r.smooth > 0.0f || r.pinch != 0.0f || r.drag > 0.0f || !r.alpha.empty() || r.jitter > 0.0f || r.direction == BrushRecipe::Direction::Inflate)
            CHECK(screenRecipeRule(r) == nullptr);
}
