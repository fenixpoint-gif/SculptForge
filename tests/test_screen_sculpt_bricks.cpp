// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Clay Block and Layer on the picture (core/ScreenRules.h) against the brush on the mesh, one stroke: straight, crossing itself, and with Alt
// going down halfway. (The quick check; the rows that are ruled on are the engine lanes' common ones.)
#include "TestHarness.h"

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
    float apartDabs = 0.03f; // of the radius, between the picture's dabs; a fifth of that is five times as close
};

struct Result {
    Mesh ours;
    float high = 0, wide = 0, apart = 0;
    size_t turned = 0, turnedToday = 0, touched = 0;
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
    Mesh today = ours;
    const Mesh was = ours;
    ScreenSculpt::View v;
    const float a = glm::radians(c.tilt);
    const glm::vec3 eye = (n * std::cos(a) + up * std::sin(a)) * 3.0f;
    v.view = glm::lookAt(eye, glm::vec3(0.0f), side);
    v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f);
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
        const int steps = std::max(1, int(glm::distance(from, to) / (kRadius * c.apartDabs)));
        for (int i = 0; i < steps; ++i) way.push_back(glm::mix(from, to, float(i) / float(steps))), down.push_back(alt);
    };
    if (c.path == Path::Straight) leg({-0.3f, 0.02f}, {0.3f, 0.02f}, c.invert);
    else if (c.path == Path::Flip) leg({-0.3f, 0.02f}, {0.3f, 0.02f}, false), leg({0.3f, 0.02f}, {-0.3f, 0.02f}, true);
    else leg({-0.25f, -0.15f}, {0.25f, 0.15f}, c.invert), leg({0.25f, 0.15f}, {0.25f, -0.15f}, c.invert), leg({0.25f, -0.15f}, {-0.25f, 0.15f}, c.invert);

    BVH ourTree, todayTree;
    ourTree.build(ours), todayTree.build(today);
    Sculptor our, by;
    ScreenSculpt::Scratch scratch;
    ScreenSculpt pic;
    CHECK(pic.begin(v, depthOf(ours, v)));
    const int each = std::max(1, int(std::round(0.15f / c.apartDabs))); // picture dabs to one of today's
    for (size_t i = 0; i < way.size(); ++i) {
        const glm::vec2 at = pen(way[i]);
        ScreenSculpt::Dab d;
        d.x = at.x, d.y = at.y, d.radius = r, d.strength = c.strength, d.share = 1.0f / float(each), d.invert = down[i], d.brush = c.brush;
        pic.dab(d);
    }
    std::vector<uint32_t> points;
    std::vector<glm::vec3> moves;
    pic.lay(ours, scratch, points, moves);
    CHECK(pic.beyond() == 0);
    CHECK(our.beginStroke(ours, "Sculpt"));
    our.moveVertices(ours, ourTree, points, moves);
    our.endStroke();

    CHECK(by.beginStroke(today, "Sculpt"));
    const glm::mat4 back = glm::inverse(v.view);
    glm::vec3 last{0.0f};
    bool first = true;
    for (size_t i = size_t(each / 2); i < way.size(); i += size_t(each)) {
        const glm::vec2 at = pen(way[i]) / float(kSize) * 2.0f - 1.0f;
        const glm::vec3 ray = glm::normalize(glm::vec3(back * glm::vec4(at.x / v.proj[0][0], at.y / v.proj[1][1], -1.0f, 0.0f)));
        RayHit hit;
        if (!todayTree.raycast(today, eye, ray, hit)) continue;
        DabParams p;
        p.center = eye + ray * hit.t, p.viewDir = ray, p.radius = r / px * -(v.view * glm::vec4(p.center, 1.0f)).z, p.strength = c.strength, p.invert = down[i];
        p.alphaUp = glm::normalize(glm::vec3(back * glm::vec4(0, 1, 0, 0)));
        p.strokeDelta = first ? glm::vec3(0.0f) : p.center - last;
        first = false, last = p.center;
        by.dab(today, todayTree, c.brush, p, Symmetry{false, false, false});
    }
    by.endStroke();

    Result out;
    float top = 0.0f, topToday = 0.0f, area = 0.0f, areaToday = 0.0f;
    for (uint32_t i = 0; i < was.positions.size(); ++i)
        top = std::max(top, std::abs(glm::dot(ours.positions[i] - was.positions[i], n))), topToday = std::max(topToday, std::abs(glm::dot(today.positions[i] - was.positions[i], n)));
    for (uint32_t i = 0; i < was.positions.size(); ++i) {
        out.apart = std::max(out.apart, glm::distance(ours.positions[i], today.positions[i]) / topToday);
        area += std::abs(glm::dot(ours.positions[i] - was.positions[i], n)) > 0.5f * topToday;
        areaToday += std::abs(glm::dot(today.positions[i] - was.positions[i], n)) > 0.5f * topToday;
        out.touched += today.positions[i] != was.positions[i];
    }
    out.high = top / topToday, out.wide = area / std::max(areaToday, 1.0f);
    for (const glm::uvec3& t : was.triangles) {
        const auto normal = [&](const Mesh& m) { return glm::cross(m.positions[t.y] - m.positions[t.x], m.positions[t.z] - m.positions[t.x]); };
        out.turned += glm::dot(normal(was), normal(ours)) < 0.0f, out.turnedToday += glm::dot(normal(was), normal(today)) < 0.0f;
    }
    std::printf("  %-10s %-8s %-7s %2.0f deg %3.0f: height %.3f, area %.3f, apart %.3f | turned %zu (%zu)\n", brushName(c.brush),
                c.path == Path::Straight ? "straight" : c.path == Path::Cross ? "cross" : "flip", c.folds < 0 ? "level" : "leaning", double(c.tilt), double(c.strength * 100.0f),
                double(out.high), double(out.wide), double(out.apart), out.turned, out.turnedToday);
    std::fflush(stdout);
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
                for (const float strength : {0.5f, 1.0f}) likeToday(compare({.brush = brush, .folds = folds, .tilt = tilt, .strength = strength}));
}

// Layer keeps each point's first direction and only grows: also where the stroke crosses itself, and where Alt goes down on the way.
TEST(screen_rules_layer_crossing_and_flipped_is_the_brush_on_the_mesh) {
    for (const Path path : {Path::Cross, Path::Flip})
        for (const float folds : {-1.0f, 0.05f})
            for (const float tilt : {0.0f, 45.0f}) likeToday(compare({.path = path, .folds = folds, .tilt = tilt}));
}

// Dabs five times as close, each a fifth: the same shape.
TEST(screen_rules_dabs_close_together_build_the_same) {
    for (const BrushType brush : {BrushType::ClayBlock, BrushType::Layer}) {
        const Result usual = compare({.brush = brush, .apartDabs = 0.15f}), close = compare({.brush = brush, .apartDabs = 0.03f});
        float most = 0.0f, top = 0.0f;
        for (size_t i = 0; i < usual.ours.positions.size(); ++i) {
            most = std::max(most, glm::distance(usual.ours.positions[i], close.ours.positions[i]));
        }
        const Mesh flat = makePlane(600, 2.0f);
        for (size_t i = 0; i < flat.positions.size(); ++i) top = std::max(top, glm::distance(usual.ours.positions[i], flat.positions[i]));
        std::printf("  %s: close dabs apart %.4f of the height\n", brushName(brush), double(most / top));
        CHECK(most < 0.01f * top);
    }
}
