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
#include <algorithm>
#include <functional>
#include <numeric>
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
    std::vector<DabParams> dabs; // today's, of the last stroke
    bool plain = false;          // today's and the picture's stroke with plain Standard
    const bool steep = folds > 0.0f && tilt > 0.0f && strength == 0.5f && (std::string(name) == "Splinters" || std::string(name) == "Bolt Head");
    std::vector<std::vector<glm::vec3>> after; // today's surface after each dab, for the two whose sides part
    bool keep = steep;
    // Today's stroke, its pen moved by `aside`; `each` is told where on the screen every dab went.
    const auto todays = [&](const glm::vec3& aside, const std::function<void(const glm::vec4&)>& each) {
    Mesh today = mesh;
    BVH mine;
    mine.build(today);
    Sculptor by;
    CHECK(by.beginStroke(today, "Sculpt"));
    dabs.clear();
    glm::vec3 last(0.0f);
    bool first = true;
    for (float t = -0.3f; t <= 0.3f; t += kRadius * 0.15f) {
        RayHit hit;
        const glm::vec3 from = side * t + eye + aside;
        if (!tree.raycast(mesh, from, look, hit)) continue;
        const glm::vec4 c = vp * glm::vec4(from + look * hit.t, 1.0f);
        DabParams p;
        RayHit now; // today's dab goes where the pen meets the surface as it is by then
        CHECK(mine.raycast(today, from, look, now));
        p.center = from + look * now.t, p.viewDir = look, p.radius = kRadius, p.strength = strength, p.invert = invert;
        p.alpha = shape.alpha.get(), p.alphaUp = shape.up;
        p.strokeDelta = first ? glm::vec3(0.0f) : p.center - last;
        last = p.center, first = false;
        if (plain)
            by.dab(today, mine, BrushType::Standard, p, Symmetry{false, false, false});
        else
            by.dabRecipe(today, mine, recipe, p, Symmetry{false, false, false});
        dabs.push_back(p);
        if (keep) after.push_back(today.positions);
        each(c);
    }
    by.endStroke();
    std::vector<glm::vec3> way(mesh.vertexCount());
    for (size_t i = 0; i < way.size(); ++i) way[i] = today.positions[i] - mesh.positions[i];
    return way;
    };
    const std::vector<glm::vec3> theirs = todays(glm::vec3(0.0f), [&](const glm::vec4& c) {
        ScreenSculpt::Dab d;
        d.x = (c.x / c.w * 0.5f + 0.5f) * kSize, d.y = (c.y / c.w * 0.5f + 0.5f) * kSize;
        d.radius = kRadius * v.proj[1][1] * 0.5f * kSize, d.strength = strength, d.invert = invert, d.rule = rule;
        CHECK(pic.dab(d));
    });
    keep = false;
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
    for (size_t i = 0; i < way.size(); ++i)
        top = std::max(top, glm::length(theirs[i])), ours = std::max(ours, glm::length(way[i])), apart = std::max(apart, glm::distance(way[i], theirs[i]));
    // (A) The rule by itself (cto): today's own dabs, one after the other on the mesh, no picture between.
    {
        const std::vector<DabParams> own = dabs;
        Mesh m = mesh;
        std::vector<uint32_t> all(m.vertexCount());
        std::iota(all.begin(), all.end(), 0u);
        bool told = false;
        float topNow = 0.0f;
        for (const glm::vec3& w : theirs) topNow = std::max(topNow, glm::length(w));
        for (size_t k = 0; k < own.size(); ++k) {
            const DabParams& p = own[k];
            const std::vector<glm::vec3> before = steep && !told ? m.positions : std::vector<glm::vec3>();
            const std::vector<glm::vec3> normals = steep && !told ? m.normals : std::vector<glm::vec3>();
            ScreenSculpt::OnMesh d;
            d.kernel = PlaneKernel::forDab(BrushType::Standard, p, -p.viewDir, p.center);
            d.share = 1.0f, d.rule = rule.get(), d.up = p.alphaUp;
            rule->onPlane(d, ScreenSculpt::Rule::Sample{all, m.positions, m.normals, {}, {}, all.size(), 1, 1});
            for (size_t i = 0; i < m.positions.size(); ++i) {
                ScreenSculpt::Point at;
                at.x = m.positions[i], at.from = mesh.positions[i], at.normal = mesh.normals[i], at.index = uint32_t(i);
                if (glm::vec3 by2; d.offset(at, by2)) m.positions[i] += by2;
            }
            m.recomputeAllNormals();
            if (steep && !told && k < after.size()) {
                size_t worstAt = 0, parted = 0, under = 0;
                float by3 = 0.0f;
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    const float e = glm::distance(m.positions[i], after[k][i]);
                    parted += e > 0.05f * topNow;
                    if (e > by3) by3 = e, worstAt = i;
                    under += glm::distance(before[i], p.center) <= kRadius * 1.4143f;
                }
                if (by3 > 0.05f * topNow) {
                    told = true;
                    const glm::vec3 was = before[worstAt], o = was - p.center;
                    const glm::vec3 up = glm::normalize(p.alphaUp - p.viewDir * glm::dot(p.alphaUp, p.viewDir)), right = glm::cross(up, -p.viewDir);
                    const float u = glm::dot(o, right) / kRadius, w = glm::dot(o, up) / kRadius;
                    const float fo = d.own.x, ft = BrushAlpha::footprintOf(under, 1.4143f);
                    const glm::vec3 wasTheirs = k ? after[k - 1][worstAt] : mesh.positions[worstAt];
                    std::printf("  PART|%s|dab %zu|points apart %zu|u %.4f v %.4f|off centre %.3f r|facing %.3f|already apart %.6f|moved ours %.6f today %.6f|"
                                "footprint ours %.5f mesh %.5f|alpha at ours %.3f at mesh %.3f\n",
                                name, k, parted, double(u), double(w), double(glm::length(o) / kRadius), double(glm::dot(normals[worstAt], p.viewDir)),
                                double(glm::distance(was, wasTheirs) / topNow), double(glm::distance(m.positions[worstAt], was) / topNow),
                                double(glm::distance(after[k][worstAt], wasTheirs) / topNow), double(fo), double(ft),
                                double(shape.alpha->sample(u, w, fo)), double(shape.alpha->sample(u, w, ft)));
                }
            }
        }
        float high = 0.0f;
        std::vector<float> off;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            const glm::vec3 mine2 = m.positions[i] - mesh.positions[i];
            high = std::max(high, glm::length(mine2));
            if (glm::length(mine2) > 1e-6f || glm::length(theirs[i]) > 1e-6f) off.push_back(glm::distance(mine2, theirs[i]));
        }
        std::sort(off.begin(), off.end());
        float top2 = 0.0f;
        for (const glm::vec3& w : theirs) top2 = std::max(top2, glm::length(w));
        const float p99 = off.empty() ? 0.0f : off[off.size() * 99 / 100], worst = off.empty() ? 0.0f : off.back();
        // Splinters and Bolt Head (cto): a point the stroke has turned past edge-on is still moved, the rule reading the normal the stroke began with
        // (asking it anew carries normals through the rule, which the free pen showed to be far worse). At most 2 such points, and no wider bar.
        const bool turned = std::string(name) == "Splinters" || std::string(name) == "Bolt Head";
        const size_t parted = size_t(off.end() - std::lower_bound(off.begin(), off.end(), 0.05f * top2));
        const bool bad = (turned ? parted > 2 : p99 >= 0.05f * top2) || std::abs(high - top2) >= 0.02f * top2;
        if (turned) std::printf("  PARTED|%s|%.2f|%.0f|%.0f|%zu points over 5 %% of the height, of %zu moved\n", name, double(folds), double(tilt), double(strength * 100), parted, off.size());
        std::printf("  ALONE|%s|%.2f|%.0f|%.0f|height %+.1f %%|p99 %.1f %%|worst %.1f %%|%s\n", name, double(folds), double(tilt), double(strength * 100),
                    double((high - top2) / top2 * 100), double(p99 / top2 * 100), double(worst / top2 * 100), bad ? "RED" : "ok");
        CHECK(!bad);
        // The picture's dabs beside today's: the pattern is read at the place divided by the dab's radius.
        if (std::string(name) == "Stone Carve" && folds > 0.0f && tilt > 0.0f && strength == 0.5f) {
            const auto ours2 = pic.onMesh(&mesh, &scratch);
            for (size_t i = 0; i < std::min(ours2.size(), own.size()); ++i) {
                const float ro = ours2[i].kernel.r, rt = own[i].radius;
                std::printf("  DAB|%zu|radius %.6f ours %.6f today|centre apart %.6f|pattern shift %.3f of a feature\n", i, double(ro), double(rt),
                            double(glm::distance(ours2[i].kernel.center, own[i].center)), double(glm::length(own[i].center) * std::abs(1.0f / ro - 1.0f / rt) / recipe.patternScale));
            }
        }
    }
    // The floor: today's brush against itself with the pen half a picture pixel aside.
    float floor = 0.0f;
    const float half = 0.5f * 1.6f / float(kSize);
    const glm::vec3 right = glm::normalize(glm::cross(look, side));
    for (const glm::vec3& aside : {side * half, side * -half, right * half, right * -half}) {
        const std::vector<glm::vec3> other = todays(aside, [](const glm::vec4&) {});
        for (size_t i = 0; i < other.size(); ++i) floor = std::max(floor, glm::distance(other[i], theirs[i]));
    }
    // Where the picture puts each dab beside where today's pen lands, along the pen's ray and across it (+ along: deeper), in radii.
    const auto pick = [&](const ScreenSculpt& of, const char* what) {
        const auto ours3 = of.onMesh(&mesh, &scratch);
        std::printf("  PICK|%s|%s|", name, what);
        float most = 0.0f, mostAcross = 0.0f;
        for (size_t i = 0; i < std::min(ours3.size(), dabs.size()); ++i) {
            const glm::vec3 e = ours3[i].kernel.center - dabs[i].center;
            const float along = glm::dot(e, look), across = glm::length(e - look * along);
            most = std::max(most, std::abs(along)), mostAcross = std::max(mostAcross, across);
            std::printf("%+.3f/%.3f ", double(along / kRadius), double(across / kRadius));
        }
        std::printf("|worst along %.3f across %.3f\n", double(most / kRadius), double(mostAcross / kRadius));
    };
    const std::string cell = name;
    if (folds > 0.0f && tilt > 0.0f && ((strength == 0.5f && (cell == "Stone Carve" || cell == "Flat Plane" || cell == "Hex Armour")) || (strength == 1.0f && cell == "Stone Carve"))) {
        pick(pic, strength == 1.0f ? "recipe 100" : "recipe 50");
        if (cell == "Stone Carve" && strength == 0.5f) { // plain Standard, the same cell
            plain = true;
            ScreenSculpt flat;
            CHECK(flat.begin(v, depth));
            todays(glm::vec3(0.0f), [&](const glm::vec4& c) {
                ScreenSculpt::Dab d;
                d.x = (c.x / c.w * 0.5f + 0.5f) * kSize, d.y = (c.y / c.w * 0.5f + 0.5f) * kSize;
                d.radius = kRadius * v.proj[1][1] * 0.5f * kSize, d.strength = strength, d.invert = invert, d.brush = BrushType::Standard;
                CHECK(flat.dab(d));
            });
            pick(flat, "Standard 50");
            plain = false;
        }
    }
    // (B) the pen free (cto): a floor under 30 %: apart at most 15 % or 1.25 x the floor; over it: the roughness (rms of the heights under the stroke) as today's.
    double mine3 = 0.0, their3 = 0.0;
    size_t under = 0;
    for (size_t i = 0; i < way.size(); ++i)
        if (glm::length(way[i]) > 1e-6f || glm::length(theirs[i]) > 1e-6f) {
            const double a = glm::dot(way[i], n), b = glm::dot(theirs[i], n);
            mine3 += a * a, their3 += b * b, ++under;
        }
    const double rough = under && their3 > 0.0 ? std::sqrt(mine3 / their3) : 0.0;
    const bool red = std::abs(ours - top) >= 0.08f * top || (floor < 0.3f * top ? apart >= std::max(0.15f * top, 1.25f * floor) : std::abs(rough - 1.0) > 0.05);
    std::printf("  CELL|%s|%.2f|%.0f|%.0f|today %.5f|height %+.1f %%|apart %.1f %%|floor %.1f %%|rough %.3f|%s\n", name, double(folds), double(tilt), double(strength * 100),
                double(top), double((ours - top) / top * 100), double(apart / top * 100), double(floor / top * 100), rough, red ? "RED" : "ok");
    const std::string cell2 = name;
    if (folds > 0.0f && tilt > 0.0f && ((strength == 0.5f && (cell2 == "Splinters" || cell2 == "Bolt Head" || cell2 == "Flat Plane" || cell2 == "Hex Armour")) || (strength == 1.0f && cell2 == "Stone Carve"))) { // the two heights, for a picture
        constexpr int w = 240, h = 120;
        for (const auto* field : {&theirs, static_cast<const std::vector<glm::vec3>*>(&way)}) {
            std::vector<float> g(size_t(w * h), 0.0f);
            for (size_t i = 0; i < field->size(); ++i) {
                const int x = int((glm::dot(mesh.positions[i], side) + 0.5f) * w), y = int((glm::dot(mesh.positions[i], right) + 0.25f) * 2.0f * h);
                if (x >= 0 && x < w && y >= 0 && y < h) g[size_t(y * w + x)] = glm::dot((*field)[i], n);
            }
            for (int y = 0; y < h; ++y) {
                std::printf("  MAP|%s|%d|%d|", name, field == &theirs ? 0 : 1, y);
                for (int x = 0; x < w; ++x) std::printf("%02x", std::clamp(int(128.0f + 127.0f * g[size_t(y * w + x)] / top), 0, 255));
                std::printf("\n");
            }
        }
    }
    CHECK(top > 0.0f);
    CHECK(!red);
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
    for (const char* name : {"Plane Cutter;", "Bevel Scrape;", "Stud Row;", "Scale Mail;", "Dragon Scales;", "Stone Carve;", "Eroded Stone;", "Skin Pores;"}) CHECK(taken.find(name) != std::string::npos);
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
        if (r.smooth > 0.0f || r.pinch != 0.0f || r.drag > 0.0f || r.direction == BrushRecipe::Direction::Inflate)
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
