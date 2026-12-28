// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Strokes on the picture (core/ScreenSculpt.h) with an alpha, a Stencil or Roll, against the same strokes with the brush on the mesh: the same dabs
// at the same places, so the pattern must lie where it lies today and stand as high.
#include "TestHarness.h"

#include "core/BVH.h"
#include "core/BrushAlpha.h"
#include "core/Precision.h"
#include "core/Primitives.h"
#include "core/RollStroke.h"
#include "core/ScreenAlpha.h"
#include "core/ScreenSculpt.h"
#include "core/ScreenSculptRay.h"
#include "core/Sculpt.h"
#include "core/Stencil.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>

using namespace sf;

namespace {

constexpr int kSize = 512;
constexpr float kRadius = 0.2f;
constexpr float kLevel = -1.0f, kRim = -2.0f; // (Case::folds)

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

// Alike from no side, so a pattern turned or mirrored doesn't pass: a tall bar to the left, a short one at the top, a faint ramp.
Image pattern() {
    Image img;
    img.width = img.height = 128;
    img.rgba.resize(size_t(img.width) * size_t(img.height) * 4, 255);
    const auto soft = [](float d) { return std::clamp(0.5f - d * 12.0f, 0.0f, 1.0f); };
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) {
            const float u = (float(x) + 0.5f) / 64.0f - 1.0f, v = 1.0f - (float(y) + 0.5f) / 64.0f;
            const float bar = soft(std::max(std::abs(u + 0.45f) - 0.15f, std::abs(v) - 0.8f)), top = soft(std::max(std::abs(u - 0.1f) - 0.5f, std::abs(v - 0.65f) - 0.15f));
            const uint8_t g = uint8_t(255.0f * std::max({bar, top, 0.15f * (u + 1.0f)}));
            for (int k = 0; k < 3; ++k) img.rgba[(size_t(y) * 128 + size_t(x)) * 4 + size_t(k)] = g;
        }
    return img;
}

enum class Kind { Alpha, Stencil, Both, Roll, Round };

struct Case {
    Kind kind = Kind::Alpha;
    float folds = kLevel;
    float tilt = 0.0f; // degrees between the view and the ground
    float strength = 0.5f;
    int strokes = 1;
    BrushType brush = BrushType::Standard;
    bool invert = false;
    bool plain = false; // (the control: the picture's dabs left round)
};

// One dab as today's brush takes it (App::dabAt): where on the picture, how it is turned, and what shapes its falloff.
struct Stamp {
    glm::vec2 at{0.0f}; // pixels, y up
    float angle = 0.0f; // the alpha's top, counter-clockwise from the top of the screen
    float focal = 0.0f, width = 1.0f;
    std::shared_ptr<const BrushAlpha> alpha;
    std::shared_ptr<const Stencil> stencil;
};

glm::vec3 topOf(const glm::mat4& back, float angle) { return glm::vec3(back * glm::vec4(-std::sin(angle), std::cos(angle), 0.0f, 0.0f)); }

struct Result {
    float high = 0, wide = 0, apart = 0, most99 = 0; // of today's height; its area; the farthest apart at one point, and at 99 of 100, of today's height
    float itself = 0, itself99 = 0;                  // ... of today's brush against itself, laid a little elsewhere: nobody can come nearer than that
    size_t turned = 0, turnedToday = 0, turnedItself = 0, touched = 0; // triangles
};

// The pen's place and the planes' points from the mesh as the dabs so far leave it, as the app has them (app/PicturePick.h); without it a stroke goes by the picture and
// by normals that were only carried along: off at a rim.
class Pen : public ScreenSculpt::Picker {
public:
    // The ray through a place of the picture and the distance to it that counts, exactly as today's side of the test has them.
    using Hit = std::function<bool(MeshRay&, glm::vec2, ScreenSculpt::Picked&)>;
    Pen(const Mesh& mesh, const BVH& tree, Hit hit) : mesh_(mesh), tree_(tree), hit_(std::move(hit)) { ray_.begin(mesh, tree); }
    bool holds() const override { return true; }
    bool pick(const ScreenSculpt::Dab& d, bool, ScreenSculpt::Picked& out) override { return hit_(ray_, {d.x, d.y}, out); }
    void laid(const ScreenSculpt::OnMesh& dab) override { ray_.add(dab); }
    void mirrored(const SymCopy& copy) override { ray_.mirror(copy); }
    void within(const glm::vec3& centre, float radius, const std::function<bool(uint32_t)>& keep, std::vector<uint32_t>& points) override {
        if (ray_.ready()) return ray_.within(centre, radius, keep, points);
        tree_.queryVertices(mesh_, centre, radius, points);
        std::erase_if(points, [&](uint32_t v) { return !keep(v); });
    }
    float moved(const glm::vec3& centre, float radius, size_t since = 0) const override { return ray_.moved(centre, radius, since); }
    size_t dabsLaid() const override { return ray_.dabsLaid(); }
    Stands point(uint32_t v) override {
        const MeshRay::At& at = ray_.at(v);
        return {at.x, at.normal, at.lean, at.weight, at.otherWeight, at.otherLean};
    }
    glm::vec3 place(uint32_t v) override { return ray_.place(v); }
    void ask(std::span<const uint32_t> points, const glm::vec3& centre, float radius) override { ray_.ask(points, centre, radius); }
    void normals(std::span<const uint32_t> points, glm::vec3* out) override { ray_.normals(points, out); }
    bool weighs() const override { return false; }

private:
    const Mesh& mesh_;
    const BVH& tree_;
    Hit hit_;
    MeshRay ray_;
};

Result compare(const Case& c) {
    Mesh ours = makePlane(600, 2.0f);
    const glm::vec3 n = ours.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    for (glm::vec3& p : ours.positions) {
        if (c.folds == kRim) {
            const float bend = std::tanh(glm::dot(p, up) * 10.0f);
            p += -up * (0.25f * bend) - n * (0.4f * kRadius * bend);
        } else if (c.folds >= 0.0f) {
            const float a = glm::dot(p, side), fold = std::sin(a * 28.0f + 0.6f * std::sin(glm::dot(p, up) * 5.0f));
            p += n * (0.05f * fold) + side * (c.folds * std::cos(a * 28.0f) * fold);
        }
    }
    ours.recomputeAllNormals();
    const Mesh was = ours;
    Mesh today = ours;
    ScreenSculpt::View v;
    const float tilt = glm::radians(c.tilt);
    const glm::vec3 eye = (n * std::cos(tilt) + up * std::sin(tilt)) * 3.0f;
    v.view = glm::lookAt(eye, glm::vec3(0.0f), side);
    v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f);
    v.width = v.height = kSize;
    const float px = v.proj[1][1] * 0.5f * kSize, r = kRadius * px / 3.0f; // pixels per unit at distance 1; the brush
    const glm::mat4 back = glm::inverse(v.view);

    const auto alpha = std::make_shared<const BrushAlpha>(BrushAlpha::fromImage(pattern(), "pattern"));
    const auto stencil = std::make_shared<Stencil>();
    stencil->set(pattern(), "pattern", "");
    stencil->size = 0.5f, stencil->angle = 0.3f;
    std::vector<Stamp> stamps;
    const auto pen = [&](float t) { // from t = 0 to 1, across the folds, not along an axis of the picture
        const glm::vec4 q = v.proj * v.view * glm::vec4(side * (0.6f * t - 0.3f) + up * (0.1f * t - 0.03f), 1.0f);
        return (glm::vec2(q) / q.w * 0.5f + 0.5f) * float(kSize);
    };
    const glm::vec2 from = pen(0.0f), to = pen(1.0f), way = to - from;
    if (c.kind == Kind::Roll) { // (window pixels go down)
        RollTiler tiler;
        std::vector<PathDab> tiles;
        const float tile = rollTilePx(r), len = glm::length(way);
        tiler.begin(from.x, -from.y, 1.0f);
        for (float at = tile; at <= len; at += tile) {
            PathDab d;
            d.x = from.x + way.x * at / len, d.y = -(from.y + way.y * at / len), d.pressure = 0.6f;
            tiler.mark(d, tiles);
        }
        tiler.end(to.x, -to.y, 0.6f, tile, tiles);
        for (const PathDab& d : tiles) stamps.push_back({{d.x, -d.y}, d.rollAngle, -1.0f, rollWidthFor(d.pressure), alpha, nullptr});
    } else {
        const int count = int(glm::length(way) / (0.15f * r)); // (whole dabs, as far apart as the brush lays them)
        for (int k = 0; k <= count; ++k)
            stamps.push_back({from + way * (float(k) / float(count)), 0.5f, 0.0f, 1.0f, c.kind == Kind::Stencil || c.kind == Kind::Round ? nullptr : alpha, c.kind == Kind::Stencil || c.kind == Kind::Both ? stencil : nullptr});
    }
    CHECK(!stamps.empty());

    // Beside, to either side: half a pixel, as far as a place on the picture is known (a dab at the edge of a fold touches the one before or the one
    // behind); ten strokes 0.4 of a step along the stroke (Roll has no steps).
    const glm::vec2 over = c.strokes == 1 || c.kind == Kind::Roll ? glm::vec2(0.35f) : way / glm::length(way) * (0.4f * 0.15f * r);
    struct Beside {
        Mesh mesh;
        BVH tree;
        Sculptor by;
        PickSmoother steady;
        glm::vec2 over{0.0f};
    };
    std::array<Beside, 2> besides;
    BVH ourTree, todayTree;
    ourTree.build(ours), todayTree.build(today);
    for (Beside& b : besides) b.mesh = was, b.tree.build(b.mesh), b.over = &b == &besides[0] ? over : -over;
    Sculptor our, by;
    const auto onMesh = [&](Mesh& m, BVH& tree, Sculptor& sc, PickSmoother& steady, const Stamp& s, glm::vec2 at) {
        const glm::vec2 ndc = at / float(kSize) * 2.0f - 1.0f;
        const glm::vec3 ray = glm::normalize(glm::vec3(back * glm::vec4(ndc.x / v.proj[0][0], ndc.y / v.proj[1][1], -1.0f, 0.0f)));
        RayHit hit;
        if (!tree.raycast(m, eye, ray, hit)) return;
        DabParams p;
        p.center = eye + ray * steady.filter(hit.t, 0.5f * kRadius), p.viewDir = ray, p.radius = r / px * -(v.view * glm::vec4(p.center, 1.0f)).z, p.strength = c.strength, p.invert = c.invert;
        p.alpha = s.alpha.get(), p.focal = s.focal, p.alphaWidth = s.width;
        p.alphaUp = topOf(back, s.angle);
        p.stencil.stencil = s.stencil.get(), p.stencil.viewProj = v.proj * v.view;
        sc.dab(m, tree, c.brush, p, Symmetry{false, false, false});
    };
    ScreenSculpt::Scratch scratch;
    for (int stroke = 0; stroke < c.strokes; ++stroke) {
        ScreenSculpt pic; // (a fresh picture for each, as in the app)
        CHECK(pic.begin(v, depthOf(ours, v)));
        pic.ground(ours, 1); // (each dab its plane from the mesh, as in the app)
        PickSmoother ourSteady;
        pic.pickWith(std::make_shared<Pen>(ours, ourTree, [&](MeshRay& mesh, glm::vec2 at, ScreenSculpt::Picked& out) {
            const glm::vec2 ndc = at / float(kSize) * 2.0f - 1.0f;
            const glm::vec3 ray = glm::normalize(glm::vec3(back * glm::vec4(ndc.x / v.proj[0][0], ndc.y / v.proj[1][1], -1.0f, 0.0f)));
            RayHit hit;
            if (!mesh.cast(eye, ray, hit, false)) return false;
            out.at = eye + ray * ourSteady.filter(hit.t, 0.5f * kRadius), out.radius = r / px * -(v.view * glm::vec4(out.at, 1.0f)).z;
            return true;
        }));
        CHECK(by.beginStroke(today, "Sculpt"));
        for (Beside& b : besides) {
            CHECK(b.by.beginStroke(b.mesh, "Sculpt"));
            b.steady = {};
        }
        PickSmoother steady; // (as the app has it)
        for (const Stamp& s : stamps) {
            ScreenSculpt::Dab d;
            d.x = s.at.x, d.y = s.at.y, d.radius = r, d.strength = c.strength, d.brush = c.brush, d.invert = c.invert;
            d.focal = s.focal;
            if (!c.plain && c.kind != Kind::Round) shapeDab(d, {s.alpha, topOf(back, s.angle), s.width, s.stencil, v.proj * v.view, 1.0f}, float(kSize));
            pic.dab(d);
            onMesh(today, todayTree, by, steady, s, s.at);
            for (Beside& b : besides) onMesh(b.mesh, b.tree, b.by, b.steady, s, s.at + b.over);
        }
        by.endStroke();
        for (Beside& b : besides) b.by.endStroke();
        std::vector<uint32_t> points;
        std::vector<glm::vec3> moves;
        pic.lay(ours, scratch, points, moves);
        CHECK(pic.beyond() == 0);
        CHECK(pic.picks());
        pic.pickWith(nullptr); // (it borrows the mesh, which moves now)
        CHECK(our.beginStroke(ours, "Sculpt"));
        our.moveVertices(ours, ourTree, points, moves);
        our.endStroke();
    }

    Result out;
    float top = 0.0f, topToday = 0.0f, area = 0.0f, areaToday = 0.0f;
    const auto height = [&](const Mesh& m, size_t i) { return glm::dot(m.positions[i] - was.positions[i], n) * (c.invert != (c.brush == BrushType::Crease) ? -1.0f : 1.0f); }; // (Crease carves)
    for (size_t i = 0; i < was.positions.size(); ++i) top = std::max(top, height(ours, i)), topToday = std::max(topToday, height(today, i));
    CHECK(topToday > 0.01f * kRadius);
    std::vector<float> off, offItself;
    for (size_t i = 0; i < was.positions.size(); ++i) {
        area += height(ours, i) > 0.1f * topToday, areaToday += height(today, i) > 0.1f * topToday;
        if (today.positions[i] == was.positions[i] && ours.positions[i] == was.positions[i]) continue;
        off.push_back(glm::distance(ours.positions[i], today.positions[i]) / topToday), offItself.push_back(std::max(glm::distance(besides[0].mesh.positions[i], today.positions[i]), glm::distance(besides[1].mesh.positions[i], today.positions[i])) / topToday);
    }
    const auto most = [](std::vector<float>& all, float share) {
        const auto at = all.begin() + std::ptrdiff_t(float(all.size() - 1) * share);
        std::nth_element(all.begin(), at, all.end());
        return *at;
    };
    CHECK(!off.empty());
    out.apart = most(off, 1.0f), out.most99 = most(off, 0.99f), out.itself = most(offItself, 1.0f), out.itself99 = most(offItself, 0.99f);
    out.high = top / topToday, out.wide = area / std::max(areaToday, 1.0f);
    std::array<size_t, 2> turnedBeside{};
    for (const glm::uvec3& t : was.triangles) {
        const auto normal = [&](const Mesh& m) { return glm::cross(m.positions[t.y] - m.positions[t.x], m.positions[t.z] - m.positions[t.x]); };
        const glm::vec3 before = normal(was);
        out.turned += glm::dot(before, normal(ours)) < 0.0f, out.turnedToday += glm::dot(before, normal(today)) < 0.0f;
        for (size_t k = 0; k < besides.size(); ++k) turnedBeside[k] += glm::dot(before, normal(besides[k].mesh)) < 0.0f;
        out.touched += normal(today) != before;
    }
    out.turnedItself = std::max(turnedBeside[0], turnedBeside[1]);
    static const char* const kKinds[] = {"alpha", "stencil", "both", "roll", "round"};
    std::printf("  %-8s %-7s %-6s %2.0f deg %s %3.0f %2d strokes: height %.3f, area %.3f, apart %.3f, p99 %.3f (today beside itself %.3f, %.3f) | turned %zu (%zu, %zu) of %zu | %.3f radii\n", brushName(c.brush), kKinds[int(c.kind)],
                c.folds == kRim ? "rim" : c.folds < 0.0f ? "level" : "folds", double(c.tilt), c.invert ? "carved" : "raised", double(c.strength * 100.0f), c.strokes, double(out.high), double(out.wide),
                double(out.apart), double(out.most99), double(out.itself), double(out.itself99), out.turned, out.turnedToday, out.turnedItself, out.touched, double(topToday / kRadius));
    std::fflush(stdout);
    return out;
}

// What isn't as today yet, and does no damage: the height is today's, nothing more than a tenth over today's turns over. Each says so in the log.
const char* known(const Case& c) {
    if (c.brush == BrushType::Clay) return "Clay with an alpha on folds turns a few more triangles";
    if (c.strokes > 1) return "ten strokes in one spot turn a few more triangles";
    return nullptr;
}

void sameAsToday(const Case& c) {
    const Result r = compare(c);
    CHECK(std::abs(r.high - 1.0f) < 0.08f);
    CHECK(std::abs(r.wide - 1.0f) < 0.08f);
    const size_t turned = std::max(r.turnedToday, r.turnedItself) + r.touched / 10000;
    // (Roll's tiles are cut off hard at their edge: a point half a pixel over it stands or doesn't, today as well.)
    const bool apart = r.apart < std::max(0.15f, 1.25f * r.itself) && r.most99 < std::max(0.08f, 1.25f * r.itself99), turns = r.turned <= turned;
    const char* const why = known(c);
    if (why && !turns) std::printf("  KNOWN: %s\n", why);
    CHECK(apart);
    CHECK(turns || (why && r.turned <= turned + turned / 8));
}

void rows(Kind kind) {
    struct Ground { float folds, tilt; };
    for (const Ground g : {Ground{kLevel, 0.0f}, Ground{kLevel, 45.0f}, Ground{0.05f, 0.0f}, Ground{kRim, 0.0f}}) {
        for (const float strength : {0.25f, 0.5f, 1.0f}) sameAsToday({.kind = kind, .folds = g.folds, .tilt = g.tilt, .strength = strength});
        sameAsToday({.kind = kind, .folds = g.folds, .tilt = g.tilt, .strokes = 10});
    }
    sameAsToday({.kind = kind, .folds = 0.05f, .tilt = 45.0f, .invert = true});
}

} // namespace

TEST(screen_sculpt_an_alpha_is_the_brush_on_the_mesh) { rows(Kind::Alpha); }

TEST(screen_sculpt_a_stencil_is_the_brush_on_the_mesh) { rows(Kind::Stencil); }

TEST(screen_sculpt_roll_is_the_brush_on_the_mesh) { rows(Kind::Roll); }

// Any brush takes a stamp, and an alpha and a Stencil at once multiply.
TEST(screen_sculpt_other_brushes_take_a_stamp_too) {
    for (const BrushType brush : {BrushType::Clay, BrushType::Flatten, BrushType::Crease}) sameAsToday({.kind = Kind::Alpha, .folds = 0.05f, .brush = brush});
    sameAsToday({.kind = Kind::Both});
    CHECK(ScreenAlpha::takes(BrushType::Clay, false) && !ScreenAlpha::takes(BrushType::Clay, true)); // (under the Stencil at a rim it isn't as today: only compared elsewhere)
    for (const Kind kind : {Kind::Alpha, Kind::Stencil}) {
        sameAsToday({.kind = kind, .brush = BrushType::Clay});
        sameAsToday({.kind = kind, .folds = 0.05f, .strength = 1.0f, .brush = BrushType::Clay});
        sameAsToday({.kind = kind, .folds = 0.05f, .tilt = 45.0f, .brush = BrushType::Clay, .invert = true});
        sameAsToday({.kind = kind, .strokes = 10, .brush = BrushType::Clay});
    }
    sameAsToday({.kind = Kind::Roll, .folds = 0.05f, .brush = BrushType::Clay});
    for (const Kind kind : {Kind::Alpha, Kind::Roll})
        for (const float strength : {0.25f, 0.5f, 1.0f}) sameAsToday({.kind = kind, .folds = kRim, .strength = strength, .brush = BrushType::Clay});
    compare({.kind = Kind::Round, .folds = 0.05f, .brush = BrushType::Clay}); // (beside Clay with an alpha: what is Clay's own)
}

// Clay at a rim, raised and carved, once and ten times over: as today's brush there. Under the Stencil only shown: that stays with the mesh (ScreenAlpha::takes).
TEST(screen_sculpt_clay_at_a_rim_is_the_brush_on_the_mesh) {
    for (const Kind kind : {Kind::Round, Kind::Stencil})
        for (const bool carved : {false, true}) {
            std::vector<Case> cases;
            for (const float strength : {0.25f, 0.5f, 1.0f}) cases.push_back({.kind = kind, .folds = kRim, .strength = strength, .brush = BrushType::Clay, .invert = carved});
            cases.push_back({.kind = kind, .folds = kRim, .strokes = 10, .brush = BrushType::Clay, .invert = carved});
            for (const Case& c : cases) {
                if (kind == Kind::Round) sameAsToday(c);
                else compare(c);
            }
        }
}

// A held point stays where it is, to the last bit, one that is hidden too, and a half held one goes about half the way: whatever shapes the dab.
TEST(screen_sculpt_a_stamp_keeps_held_points) {
    const Mesh mesh = makePlane(200, 2.0f);
    const glm::vec3 n = mesh.normals[0], up = std::abs(n.y) > 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0), side = glm::normalize(glm::cross(up, n));
    ScreenSculpt::View v;
    v.view = glm::lookAt(n * 3.0f, glm::vec3(0.0f), up), v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 10.0f), v.width = v.height = kSize;
    const auto alpha = std::make_shared<const BrushAlpha>(BrushAlpha::fromImage(pattern(), "pattern"));
    std::vector<float> weights(mesh.vertexCount());
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = std::array{0.0f, 1.0f, -1.0f, 0.5f}[size_t(glm::dot(mesh.positions[i], side) * 20.0f + 100.0f) % 4];
    const auto laid = [&](std::span<const float> held) {
        ScreenSculpt pic;
        CHECK(pic.begin(v, depthOf(mesh, v)));
        pic.ground(mesh, 1, nullptr, held.empty() ? ScreenSculpt::Weight() : [held](uint32_t i) { return held[i]; });
        ScreenSculpt::Dab d;
        d.x = d.y = 0.5f * kSize, d.radius = 80.0f;
        shapeDab(d, {alpha, up, 1.0f, nullptr, v.proj * v.view, 1.0f}, float(kSize));
        CHECK(pic.dab(d));
        ScreenSculpt::Scratch scratch;
        scratch.weights = held;
        std::vector<uint32_t> points;
        std::vector<glm::vec3> moves, all(mesh.vertexCount(), glm::vec3(0.0f));
        pic.lay(mesh, scratch, points, moves);
        for (size_t i = 0; i < points.size(); ++i) all[points[i]] = moves[i];
        return all;
    };
    const std::vector<glm::vec3> held = laid(weights), open = laid({});
    size_t still = 0, went = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] <= 0.0f) {
            CHECK(held[i] == glm::vec3(0.0f));
            still += open[i] != glm::vec3(0.0f);
        } else {
            went += held[i] != glm::vec3(0.0f);
            CHECK(glm::distance(held[i], open[i] * weights[i]) < 1e-5f);
        }
    }
    CHECK(still > 100 && went > 100);
}

// A stamped stroke that crosses one not yet on the mesh is done again once that is: with its own alpha, turn and Stencil, as if the pen had waited.
TEST(screen_sculpt_a_stamped_stroke_begun_on_another_is_done_again_as_it_was) {
    Mesh mesh = makeIcosphere(7);
    mesh.recomputeAllNormals();
    ScreenSculpt::View v;
    v.view = glm::lookAt(glm::vec3(0.0f, 0.0f, 6.0f), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)), v.proj = glm::perspective(0.5f, 1.0f, 0.1f, 20.0f), v.width = v.height = kSize;
    const auto alpha = std::make_shared<const BrushAlpha>(BrushAlpha::fromImage(pattern(), "pattern"));
    const auto stencil = std::make_shared<Stencil>();
    stencil->set(pattern(), "pattern", "");
    stencil->size = 0.7f, stencil->center = {0.92f, 0.5f}; // (its bar across the second stroke)
    const auto draw = [&](ScreenSculpt& pic, int stroke, float turn = 0.4f) { // two that cross, near the outline; each dab turned another way
        for (int k = 0; k <= 12; ++k) {
            const float t = float(k) / 12.0f;
            ScreenSculpt::Dab d;
            d.x = kSize * (stroke ? 0.66f + 0.2f * t : 0.78f), d.y = kSize * (stroke ? 0.52f : 0.4f + 0.25f * t), d.radius = 45.0f, d.strength = 0.8f;
            shapeDab(d, {alpha, topOf(glm::inverse(v.view), turn * float(k)), 1.0f, stroke ? stencil : nullptr, v.proj * v.view, 1.0f}, float(kSize));
            pic.dab(d);
        }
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
    const auto apart = [](const Mesh& a, const Mesh& b) {
        float most = 0.0f;
        for (size_t i = 0; i < a.positions.size(); ++i) most = std::max(most, glm::distance(a.positions[i], b.positions[i]));
        return most;
    };
    ScreenSculpt::Dab press;
    press.x = kSize * 0.66f, press.y = kSize * 0.52f, press.radius = 45.0f;
    const ScreenSculpt::Rect all{0, 0, kSize, kSize};
    ScreenSculpt one, two, waited, anew;
    BVH tree;
    const ScreenSculpt::Cast cast = [&](const glm::vec3& from, const glm::vec3& way, glm::vec3& at) {
        RayHit hit;
        if (!tree.raycast(mesh, from, way, hit)) return false;
        at = hit.position;
        return true;
    };
    tree.build(mesh);
    CHECK(one.begin(v, ScreenSculpt::castDepth(v, all, cast)));
    one.ground(mesh, 4);
    draw(one, 0);
    two.beginOn(one);
    draw(two, 1);
    lay(one, mesh);
    const Mesh was = mesh;
    BVH now; // (the mesh with the first stroke on it)
    now.build(mesh);
    const ScreenSculpt::Cast castNow = [&](const glm::vec3& from, const glm::vec3& way, glm::vec3& at) {
        RayHit hit;
        if (!now.raycast(was, from, way, hit)) return false;
        at = hit.position;
        return true;
    };
    CHECK(waited.begin(v, ScreenSculpt::castDepth(v, all, castNow)));
    waited.ground(was, 4, &press);
    draw(waited, 1);
    CHECK(two.crosses());
    ScreenSculpt::Press as;
    as.each = 4, as.brush = press;
    CHECK(two.again(anew, was, as, castNow) == ScreenSculpt::Again::Done);
    ScreenSculpt unturned; // (the ruler says no: the same dabs, none turned)
    CHECK(unturned.begin(v, ScreenSculpt::castDepth(v, all, castNow)));
    unturned.ground(was, 4, &press);
    draw(unturned, 1, 0.0f);
    Mesh right = was, redone = was, wrong = was;
    lay(waited, right), lay(anew, redone), lay(unturned, wrong);
    const float height = apart(right, was), off = apart(redone, right) / height;
    std::printf("  a stamped stroke done again: %.5f of the height off the one that waited (none turned: %.3f), height %.4f\n", double(off), double(apart(wrong, right) / height), double(height));
    CHECK(height > 0.01f);
    CHECK(off < 1e-3f);
    CHECK(apart(wrong, right) > 0.1f * height);
}

// The ruler says no: the same strokes laid round are far from today's.
TEST(screen_sculpt_a_stamp_left_out_shows) {
    for (const Kind kind : {Kind::Alpha, Kind::Stencil, Kind::Roll}) CHECK(compare({.kind = kind, .plain = true}).apart > 0.3f);
}
