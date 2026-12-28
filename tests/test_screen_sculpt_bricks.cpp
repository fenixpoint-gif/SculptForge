// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Clay Block and Layer on the picture (core/ScreenRules.h) against the brush on the mesh, one stroke: straight, crossing itself, and with Alt
// going down halfway. (The quick check; the rows that are ruled on are the engine lanes' common ones.)
#include "TestHarness.h"

#include "app/DabPick.h"
#include "app/PicturePick.h"
#include "core/BVH.h"
#include "core/Primitives.h"
#include "core/ScreenSculpt.h"
#include "core/Sculpt.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace sf;

namespace {

constexpr int kSize = 512;
constexpr float kRadius = 0.2f;

std::vector<float> depthOf(const Mesh& m, const ScreenSculpt::View& v) { // every triangle, by hand
    std::vector<float> depth(size_t(kSize) * kSize, 1.0f);
    const glm::mat4 vp = v.proj * v.view;
    for (const glm::uvec3& t : m.triangles) {
        glm::vec3 q[3];
        for (int k = 0; k < 3; ++k) {
            const glm::vec4 c = vp * glm::vec4(m.positions[t[k]], 1.0f);
            q[k] = glm::vec3((c.x / c.w * 0.5f + 0.5f) * kSize, (c.y / c.w * 0.5f + 0.5f) * kSize, c.z / c.w * 0.5f + 0.5f);
        }
        const float area = (q[1].x - q[0].x) * (q[2].y - q[0].y) - (q[1].y - q[0].y) * (q[2].x - q[0].x);
        if (std::abs(area) < 1e-9f) continue;
        const int x0 = std::max(0, int(std::floor(std::min({q[0].x, q[1].x, q[2].x})))), x1 = std::min(kSize - 1, int(std::max({q[0].x, q[1].x, q[2].x})));
        const int y0 = std::max(0, int(std::floor(std::min({q[0].y, q[1].y, q[2].y})))), y1 = std::min(kSize - 1, int(std::max({q[0].y, q[1].y, q[2].y})));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const float px = float(x) + 0.5f, py = float(y) + 0.5f;
                const float u = ((q[1].x - px) * (q[2].y - py) - (q[1].y - py) * (q[2].x - px)) / area, w = ((q[2].x - px) * (q[0].y - py) - (q[2].y - py) * (q[0].x - px)) / area;
                if (u < 0.0f || w < 0.0f || u + w > 1.0f) continue;
                float& d = depth[size_t(y) * kSize + size_t(x)];
                d = std::min(d, u * q[0].z + w * q[1].z + (1.0f - u - w) * q[2].z);
            }
    }
    return depth;
}

enum class Path { Straight, Cross, Flip };

struct Case {
    BrushType brush = BrushType::Layer;
    Path path = Path::Straight;
    float folds = -1.0f, tilt = 0.0f, strength = 0.5f;
    bool invert = false;
    size_t ground = 1;                 // pic.ground() takes every n-th point: the app's way (0: never called)
    float sheet = 0.0f;                // a second wall this far behind the first, in brush radii (a thin sheet)
    bool axis = true, smoother = true; // today's brush as the app feeds it: the view's axis, and the pick's filter (DabPick.h)
};

struct Result {
    Mesh ours;
    float high = 0, wide = 0, apart = 0;
    float farthest = 0; // the longest move one dab gave one point, of that dab's reach
    float said = 0;     // ... and the longest of what the rule says of itself: above 1 the pen's ray misses corners
    size_t turned = 0, turnedToday = 0, touched = 0;
    float wall = 1, wallToday = 1, back = 0, backToday = 0; // a sheet: its least thickness, of what it was; the far wall's move, in radii
    float top = 0, topToday = 0;                            // the highest (deepest) move along the ground's normal
};

Result compare(const Case& c) {
    Mesh ours = makePlane(600, 2.0f);
    const glm::vec3 n = ours.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    if (c.folds >= 0.0f)
        for (glm::vec3& p : ours.positions) {
            const float a = glm::dot(p, side), fold = std::sin(a * 28.0f + 0.6f * std::sin(glm::dot(p, up) * 5.0f));
            p += n * (0.05f * fold) + side * (c.folds * std::cos(a * 28.0f) * fold);
        }
    ours.recomputeAllNormals();
    const uint32_t layer = uint32_t(ours.positions.size());
    if (c.sheet > 0.0f) { // the far wall, facing the other way
        const std::vector<glm::vec3> under = ours.positions;
        const std::vector<glm::uvec3> faces = ours.triangles;
        for (const glm::vec3& p : under) ours.positions.push_back(p - n * (c.sheet * kRadius));
        for (const glm::uvec3& q : faces) ours.triangles.push_back(glm::uvec3(q.x, q.z, q.y) + layer);
        ours.normals.resize(ours.positions.size());
        ours.rebuildTopology();
        ours.recomputeAllNormals();
    }
    Mesh today = ours;
    const Mesh was = ours;
    const float a = glm::radians(c.tilt);
    Camera cam; // the app's, 3 away, `side` up
    cam.target = glm::vec3(0.0f), cam.distance = 3.0f, cam.fovY = 0.5f, cam.aspect = 1.0f;
    cam.setOrientation(glm::quatLookAt(-(n * std::cos(a) + up * std::sin(a)), side));
    ScreenSculpt::View v;
    v.view = cam.view(), v.proj = cam.projection();
    v.width = v.height = kSize;
    const float px = v.proj[1][1] * 0.5f * kSize, r = kRadius * px / 3.0f;
    const auto pen = [&](const glm::vec2& at) { // (across the folds, along them)
        const glm::vec4 q = v.proj * v.view * glm::vec4(side * at.x + up * at.y, 1.0f);
        return (glm::vec2(q) / q.w * 0.5f + 0.5f) * float(kSize);
    };
    // The pen's way, in the ground's plane; down[i]: Alt held there.
    std::vector<glm::vec2> way;
    std::vector<bool> down;
    const auto leg = [&](glm::vec2 from, glm::vec2 to, bool alt) {
        const int steps = std::max(1, int(glm::distance(from, to) / (kRadius * 0.15f))) /* today's spacing: whole dabs, both at the same places */;
        for (int i = 0; i < steps; ++i) way.push_back(glm::mix(from, to, float(i) / float(steps))), down.push_back(alt);
    };
    if (c.path == Path::Straight) leg({-0.3f, 0.02f}, {0.3f, 0.02f}, c.invert);
    else if (c.path == Path::Flip) leg({-0.3f, 0.02f}, {0.3f, 0.02f}, false), leg({0.3f, 0.02f}, {-0.3f, 0.02f}, true);
    else leg({-0.25f, -0.15f}, {0.25f, 0.15f}, c.invert), leg({0.25f, 0.15f}, {0.25f, -0.15f}, c.invert), leg({0.25f, -0.15f}, {-0.25f, 0.15f}, c.invert);

    // Today's brush on a mesh, the pen `aside` of its way, in pixels.
    const auto play = [&](Sculptor& sc, Mesh& m, BVH& tree, const glm::vec2& aside) {
        CHECK(sc.beginStroke(m, "Sculpt"));
        const glm::mat4 back = glm::inverse(v.view);
        glm::vec3 last{0.0f};
        bool first = true;
        PickSmoother steady;
        for (size_t i = 0; i < way.size(); ++i) {
            const glm::vec2 at = pen(way[i]) + aside;
            DabPickFrom f;
            f.camera = cam, f.canvas = glm::vec4(0.0f, 0.0f, float(kSize), float(kSize));
            f.x = at.x, f.y = float(kSize) - at.y, f.radiusPx = r;
            DabParams p;
            const auto cast = [&](const glm::vec3& o, const glm::vec3& d, bool culling, RayHit& h) { return tree.raycast(m, o, d, h, culling); };
            if (!pickDabAgain(f, cast, c.smoother ? &steady : nullptr, p)) continue;
            if (!c.axis) p.viewDir = glm::normalize(p.center - cam.position()); // (the pen's line of sight)
            p.strength = c.strength, p.invert = down[i];
            p.alphaUp = glm::normalize(glm::vec3(back * glm::vec4(0, 1, 0, 0)));
            p.strokeDelta = first ? glm::vec3(0.0f) : p.center - last;
            first = false, last = p.center;
            sc.dab(m, tree, c.brush, p, Symmetry{false, false, false});
        }
        sc.endStroke();
    };
    BVH ourTree, todayTree;
    ourTree.build(ours), todayTree.build(today);
    Sculptor our, by;
    ScreenSculpt::Scratch scratch;
    ScreenSculpt pic;
    CHECK(pic.begin(v, depthOf(ours, v)));
    { // the mesh, lent while the pen is down, as the app lends it
        PicturePickFrom from;
        from.pick.camera = cam, from.pick.canvas = glm::vec4(0.0f, 0.0f, float(kSize), float(kSize));
        pic.pickWith(std::make_shared<PicturePick>(from, ours, ourTree));
    }
    if (c.ground) pic.ground(ours, c.ground);
    for (size_t i = 0; i < way.size(); ++i) {
        const glm::vec2 at = pen(way[i]);
        ScreenSculpt::Dab d;
        d.x = at.x, d.y = at.y, d.radius = d.full = r, d.strength = c.strength, d.share = 1.0f, d.invert = down[i], d.brush = c.brush;
        pic.dab(d);
    }
    pic.pickWith(nullptr);
    std::vector<uint32_t> points;
    std::vector<glm::vec3> moves;
    pic.lay(ours, scratch, points, moves);
    CHECK(pic.beyond() == 0);
    CHECK(our.beginStroke(ours, "Sculpt"));
    our.moveVertices(ours, ourTree, points, moves);
    our.endStroke();

    play(by, today, todayTree, glm::vec2(0.0f));

    Result out;
    { // the same dabs over every point once more, to see how far each one moves it
        std::vector<glm::vec3> at = was.positions;
        std::vector<float> note(at.size(), 0.0f);
        for (const ScreenSculpt::OnMesh& one : pic.onMesh(nullptr, nullptr))
            for (uint32_t i = 0; i < at.size(); ++i) {
                ScreenSculpt::Point p{at[i], was.positions[i], was.normals[i], 1.0f, i, note[i]};
                glm::vec3 by(0.0f);
                if (!one.offset(p, by)) continue;
                out.farthest = std::max(out.farthest, glm::length(by) / one.reach());
                if (one.rule) out.said = std::max(out.said, glm::length(by) / one.rule->most(one, 0.0f)); // (Clay, printed beside, has none)
                at[i] += by, note[i] = p.note;
            }
    }
    float top = 0.0f, topToday = 0.0f, area = 0.0f, areaToday = 0.0f;
    for (uint32_t i = 0; i < was.positions.size(); ++i)
        top = std::max(top, std::abs(glm::dot(ours.positions[i] - was.positions[i], n))), topToday = std::max(topToday, std::abs(glm::dot(today.positions[i] - was.positions[i], n)));
    for (uint32_t i = 0; i < was.positions.size(); ++i) {
        out.apart = std::max(out.apart, glm::distance(ours.positions[i], today.positions[i]) / topToday);
        area += std::abs(glm::dot(ours.positions[i] - was.positions[i], n)) > 0.5f * topToday;
        areaToday += std::abs(glm::dot(today.positions[i] - was.positions[i], n)) > 0.5f * topToday;
        out.touched += today.positions[i] != was.positions[i];
    }
    out.top = top, out.topToday = topToday;
    out.high = top / topToday, out.wide = area / std::max(areaToday, 1.0f);
    for (const glm::uvec3& t : was.triangles) {
        const auto normal = [&](const Mesh& m) { return glm::cross(m.positions[t.y] - m.positions[t.x], m.positions[t.z] - m.positions[t.x]); };
        out.turned += glm::dot(normal(was), normal(ours)) < 0.0f, out.turnedToday += glm::dot(normal(was), normal(today)) < 0.0f;
    }
    // Today's own count moves with a hair's difference in the pick: the bar is the most of five plays, as it is and half a pixel aside four ways.
    for (const glm::vec2 aside : {glm::vec2(0.5f, 0.0f), glm::vec2(-0.5f, 0.0f), glm::vec2(0.0f, 0.5f), glm::vec2(0.0f, -0.5f)}) {
        Mesh other = was;
        BVH tree;
        tree.build(other);
        Sculptor sc;
        play(sc, other, tree, aside);
        size_t turned = 0;
        for (const glm::uvec3& t : was.triangles) {
            const auto normal = [&](const Mesh& m) { return glm::cross(m.positions[t.y] - m.positions[t.x], m.positions[t.z] - m.positions[t.x]); };
            turned += glm::dot(normal(was), normal(other)) < 0.0f;
        }
        out.turnedToday = std::max(out.turnedToday, turned);
    }
    std::printf("  g%zu a%d s%d %-10s %-8s %-7s %2.0f deg %3.0f: height %.3f, area %.3f, apart %.3f | turned %zu (%zu)\n", c.ground, int(c.axis), int(c.smoother), brushName(c.brush),
                c.path == Path::Straight ? "straight" : c.path == Path::Cross ? "cross" : "flip", c.folds < 0 ? "level" : "leaning", double(c.tilt), double(c.strength * 100.0f),
                double(out.high), double(out.wide), double(out.apart), out.turned, out.turnedToday);
    std::fflush(stdout);
    if (c.sheet > 0.0f) {
        const float thick = c.sheet * kRadius;
        for (uint32_t i = 0; i < layer; ++i) {
            out.wall = std::min(out.wall, glm::dot(ours.positions[i] - ours.positions[layer + i], n) / thick);
            out.wallToday = std::min(out.wallToday, glm::dot(today.positions[i] - today.positions[layer + i], n) / thick);
            out.back = std::max(out.back, glm::distance(ours.positions[layer + i], was.positions[layer + i]) / kRadius);
            out.backToday = std::max(out.backToday, glm::distance(today.positions[layer + i], was.positions[layer + i]) / kRadius);
        }
        std::printf("    sheet %.2f r %s: wall left %.3f (today %.3f), far wall moved %.4f r (today %.4f)\n", double(c.sheet), c.invert ? "carved" : "raised",
                    double(out.wall), double(out.wallToday), double(out.back), double(out.backToday));
    }
    out.ours = std::move(ours);
    return out;
}

void likeToday(const Result& r) {
    CHECK(std::abs(r.high - 1.0f) < 0.08f);
    CHECK(std::abs(r.wide - 1.0f) < 0.08f);
    CHECK(r.turned <= r.turnedToday + r.touched / 10000);
}

} // namespace

TEST(screen_rules_clay_block_and_layer_are_the_brush_on_the_mesh) {
    for (const BrushType brush : {BrushType::ClayBlock, BrushType::Layer})
        for (const float folds : {-1.0f, 0.05f})
            for (const float tilt : {0.0f, 45.0f})
                for (const float strength : {0.5f, 1.0f})
                    for (const size_t each : {size_t(1), size_t(8)}) likeToday(compare({.brush = brush, .folds = folds, .tilt = tilt, .strength = strength, .ground = each}));
}

// Layer keeps each point's first direction and only grows: also where the stroke crosses itself, and where Alt goes down on the way.
TEST(screen_rules_layer_crossing_and_flipped_is_the_brush_on_the_mesh) {
    for (const Path path : {Path::Cross, Path::Flip})
        for (const float folds : {-1.0f, 0.05f})
            for (const float tilt : {0.0f, 45.0f})
                for (const size_t each : {size_t(1), size_t(8)}) likeToday(compare({.path = path, .folds = folds, .tilt = tilt, .ground = each}));
}

// The pen's ray on the picture has to know how far a dab moves a point. Layer stays within its reach; Clay Block pulls to a plane beside the dab's middle, as
// today's does, and goes farther (printed: it has to be said by the rule). Intensity 100, both signs.
TEST(screen_rules_clay_block_and_layer_move_no_point_farther_than_they_reach) {
    for (const BrushType brush : {BrushType::ClayBlock, BrushType::Layer})
        for (const Path path : {Path::Straight, Path::Cross, Path::Flip})
            for (const float folds : {-1.0f, 0.05f})
                for (const bool invert : {false, true}) {
                    const Result r = compare({.brush = brush, .path = path, .folds = folds, .strength = 1.0f, .invert = invert});
                    std::printf("    farthest move of a dab: %.3f of its reach\n", double(r.farthest));
                    CHECK(r.farthest > 0.0f);
                    CHECK(r.said <= 1.0f);
                    if (brush == BrushType::Layer) CHECK(r.farthest <= 1.0f);
                }
}

// Thin sheets: the plane must not take its place from the far wall too. Today's brush tears such a sheet itself, so the bar is the sheet's own: the walls
// stay apart, the ground rises (or sinks) as today's brush makes a thick body do, nothing turns over.
TEST(screen_rules_clay_block_on_a_thin_sheet_keeps_it_whole) {
    for (const float strength : {0.5f, 1.0f})
        for (const bool invert : {false, true}) {
            const Result thick = compare({.brush = BrushType::ClayBlock, .strength = strength, .invert = invert});
            for (const float sheet : {0.05f, 0.2f}) compare({.brush = BrushType::Clay, .strength = strength, .invert = invert, .sheet = sheet}); // (Clay's figures beside: printed only)
            for (const float sheet : {0.05f, 0.1f, 0.2f}) {
                const Result r = compare({.brush = BrushType::ClayBlock, .strength = strength, .invert = invert, .sheet = sheet});
                std::printf("    of a thick body's height by today's brush: %.3f\n", double(r.top / thick.topToday));
                CHECK(std::abs(r.top / thick.topToday - 1.0f) < 0.08f);
                CHECK(r.wall >= std::min(r.wallToday, 1.0f) - 0.1f);
                CHECK(r.turned <= r.turnedToday);
                CHECK(r.said <= 1.0f);
            }
        }
}
