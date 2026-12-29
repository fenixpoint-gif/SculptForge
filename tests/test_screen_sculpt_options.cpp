// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Brush options on strokes laid from the picture (core/ScreenSculpt.h): the same stroke with the option on the brush on the mesh is the measure.
// Each case first shows that the option changes today's stroke, then that it changes ours, on the finished mesh laid at once and on the pen's own points.
#include "TestHarness.h"

#include "core/BVH.h"
#include "core/Primitives.h"
#include "core/ScreenSculpt.h"
#include "core/Sculpt.h"

#include <glm/gtc/matrix_transform.hpp>

#include <cmath>
#include <cstdio>
#include <functional>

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

// Folds that lean over each other, their ridges running up the view.
Mesh folds() {
    Mesh m = makePlane(600, 2.0f);
    const glm::vec3 n = m.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    for (glm::vec3& p : m.positions) {
        const float a = glm::dot(p, side), fold = std::sin(a * 28.0f);
        p += n * (0.05f * fold) + side * (0.05f * std::cos(a * 28.0f) * fold);
    }
    m.recomputeAllNormals();
    return m;
}

using Option = std::function<void(DabParams&)>;

// One stroke across the view with the brush on the mesh, dab by dab.
Mesh today(const Mesh& start, const ScreenSculpt::View& v, const glm::vec3& eye, const std::function<glm::vec2(float)>& pen, float r, const Option& option) {
    Mesh m = start;
    BVH tree;
    tree.build(m);
    Sculptor sc;
    CHECK(sc.beginStroke(m, "Sculpt"));
    const glm::mat4 back = glm::inverse(v.view);
    int i = 0;
    for (float t = -0.3f; t <= 0.3f; t += kRadius * 0.03f, ++i) {
        if (i % 5 != 2) continue; // (a fifth of a dab each on the picture: a whole one here, at their middle)
        const glm::vec2 at = pen(t) / float(kSize) * 2.0f - 1.0f;
        const glm::vec3 ray = glm::normalize(glm::vec3(back * glm::vec4(at.x / v.proj[0][0], at.y / v.proj[1][1], -1.0f, 0.0f)));
        RayHit hit;
        if (!tree.raycast(m, eye, ray, hit)) continue;
        DabParams p;
        p.center = eye + ray * hit.t, p.viewDir = ray, p.eye = eye, p.strength = 0.5f;
        p.radius = r / (v.proj[1][1] * 0.5f * kSize) * -(v.view * glm::vec4(p.center, 1.0f)).z;
        option(p);
        sc.dab(m, tree, BrushType::Standard, p, Symmetry{false, false, false});
    }
    sc.endStroke();
    return m;
}

void check(const char* name, const Mesh& start, float tilt, const Option& option, const std::function<void(ScreenSculpt::Dab&)>& ourOption) {
    const glm::vec3 n = makePlane(2, 2.0f).normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    ScreenSculpt::View v;
    const float a = glm::radians(tilt);
    const glm::vec3 eye = (n * std::cos(a) + up * std::sin(a)) * 3.0f;
    v.view = glm::lookAt(eye, glm::vec3(0.0f), side);
    v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f);
    v.width = v.height = kSize;
    const float r = kRadius * (v.proj[1][1] * 0.5f * kSize) / 3.0f;
    const std::function<glm::vec2(float)> pen = [&](float t) {
        const glm::vec4 q = v.proj * v.view * glm::vec4(side * t + up * 0.02f, 1.0f);
        return (glm::vec2(q) / q.w * 0.5f + 0.5f) * float(kSize);
    };
    const Mesh with = today(start, v, eye, pen, r, option), without = today(start, v, eye, pen, r, [](DabParams&) {});

    for (const size_t each : {size_t(0), size_t(1), size_t(8)}) { // (0: the plane sampled at the lay; else the pen's own points)
        const auto laid = [&](bool on) {
            Mesh m = start;
            ScreenSculpt pic;
            ScreenSculpt::Scratch scratch;
            CHECK(pic.begin(v, depthOf(m, v)));
            if (each) pic.ground(m, each);
            for (float t = -0.3f; t <= 0.3f; t += kRadius * 0.03f) {
                ScreenSculpt::Dab d;
                d.x = pen(t).x, d.y = pen(t).y, d.radius = r, d.strength = 0.5f, d.share = 0.2f;
                if (on) ourOption(d);
                pic.dab(d);
            }
            std::vector<uint32_t> points;
            std::vector<glm::vec3> moves;
            pic.lay(m, scratch, points, moves);
            for (size_t k = 0; k < points.size(); ++k) m.positions[points[k]] += moves[k];
            return m;
        };
        const Mesh ours = laid(true), plain = laid(false);
        float top = 0.0f, changes = 0.0f, apart = 0.0f, ourChange = 0.0f;
        for (size_t i = 0; i < start.positions.size(); ++i) {
            top = std::max(top, glm::distance(with.positions[i], start.positions[i]));
            changes = std::max(changes, glm::distance(with.positions[i], without.positions[i]));
            ourChange = std::max(ourChange, glm::distance(ours.positions[i], plain.positions[i]));
            apart = std::max(apart, glm::distance(with.positions[i], ours.positions[i]));
        }
        std::printf("  %-14s each %zu: option changes today's stroke by %.3f of its height, ours by %.3f | apart %.3f\n", name, each, double(changes / top), double(ourChange / top),
                    double(apart / top));
        float oursTop = 0.0f, plainTop = 0.0f, withoutTop = 0.0f;
        for (size_t i = 0; i < start.positions.size(); ++i) {
            oursTop = std::max(oursTop, glm::distance(ours.positions[i], start.positions[i])), plainTop = std::max(plainTop, glm::distance(plain.positions[i], start.positions[i]));
            withoutTop = std::max(withoutTop, glm::distance(without.positions[i], start.positions[i]));
        }
        std::printf("  heights: today capped %.5f free %.5f | ours capped %.5f free %.5f\n", double(top), double(withoutTop), double(oursTop), double(plainTop));
        CHECK(top > 0.0f);
        CHECK(changes > 0.1f * top); // (the control: without this the line after the next could not fail)
        CHECK(ourChange > 0.1f * top);
        CHECK(apart < 0.08f * top);
    }
}

} // namespace

TEST(screen_sculpt_option_accumulate_off) {
    check("accumulate off", makePlane(600, 2.0f), 0.0f, [](DabParams& p) { p.accumulate = false; }, [](ScreenSculpt::Dab& d) { d.accumulate = false; });
}
