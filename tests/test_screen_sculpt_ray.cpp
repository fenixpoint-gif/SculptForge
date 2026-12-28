// MeshRay against every point through every dab.
#include "TestHarness.h"
#include "core/BVH.h"
#include "core/Primitives.h"
#include "core/ScreenAlpha.h"
#include "core/ScreenSculptLeans.h"
#include "core/ScreenSculptRay.h"

#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

using namespace sf;

namespace {

// One stroke along the top of the ring. Every `every` dabs, rays round the pen and beside it: MeshRay against every point through every dab.
// `back`: the dabs go to and fro over one place this wide (radians), 0: straight on. `side`: rays each way from the pen's.
void against(const Mesh& start, const char* name, BrushType type, float radius, int dabs, float back, int every, int side,
             const ScreenSculpt::Weight& weight = {}, const ScreenSculpt::Weight& atReach = {}, bool invert = false, int close = 0) {
    BVH tree;
    tree.build(start);
    MeshRay ray;
    ray.begin(start, tree, weight, atReach);
    Mesh bent = start;
    std::vector<glm::vec3> keeps(start.vertexCount(), ScreenSculpt::Point{}.from); // (Clay's memory, a point's own)
    BVH bentTree;
    bentTree.build(bent);
    size_t rays = 0, differ = 0, over = 0;
    double worst = 0.0, ms = 0.0;
    bool stale = false;
    for (int k = 0; k < dabs; ++k) {
        float gone = 0.15f * radius * float(k);
        if (back > 0.0f) gone = back - std::abs(std::fmod(gone, 2.0f * back) - back);
        const float at = -0.4f + gone;
        const glm::vec3 way = glm::normalize(glm::vec3(0.1f, -1.0f, 0.15f));
        const glm::vec3 from = glm::vec3(std::cos(at), 0.0f, std::sin(at)) - way * 3.0f;
        RayHit a, b;
        const auto t0 = std::chrono::steady_clock::now();
        const bool hitA = ray.cast(from, way, a);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool check = k % every == 0 || k + 1 == dabs || (close > 0 && k >= close && k % 10 == 0); // (`close`: every tenth dab from there on)
        if (check) {
            if (stale) bentTree.refitAll(bent), stale = false;
            for (int i = -side; i <= side; ++i)
                for (int j = -side; j <= side; ++j) {
                    const glm::vec3 o = from + glm::vec3(1.35f * radius * float(i) / float(side), 0.0f, 1.35f * radius * float(j) / float(side));
                    RayHit x, y;
                    const bool there = ray.cast(o, way, x), truly = bentTree.raycast(bent, o, way, y);
                    ++rays;
                    if (there != truly) ++differ;
                    else if (there) {
                        const double e = std::abs(x.t - y.t) / radius;
                        worst = std::max(worst, e), over += e > 1e-4;
                    }
                }
        }
        if (!hitA) continue;
        // (the dab lands where the ray hit: its place needn't be checked here to be a fair dab)
        ScreenSculpt::OnMesh d;
        DabParams p;
        p.center = a.position, p.viewDir = way, p.radius = radius, p.strength = 1.0f;
        p.strokeDelta = glm::vec3(0.0f, 0.0f, 1.0f);
        p.invert = invert;
        d.kernel = PlaneKernel::forDab(type, p, a.normal, a.position);
        ray.add(d);
        for (size_t v = 0; v < bent.vertexCount(); ++v) {
            ScreenSculpt::Point q;
            q.x = bent.positions[v], q.from = keeps[v];
            if (weight) q.weight = weight(uint32_t(v));
            if (atReach && q.weight >= 0.0f && atReach(uint32_t(v)) < 0.0f) q.weight = -1.0f; // (not there: it stays where it was)
            if (d.take(q, false)) bent.positions[v] = q.x;
            keeps[v] = q.from;
        }
        stale = true;
    }
    std::printf("%s brush %d radius %.2f, %d dabs: %zu rays, hit or miss differs on %zu, depth over 1e-4 r on %zu, worst %.5f r; pen's cast %.3f ms a dab\n", name, int(type), radius, dabs, rays,
                differ, over, worst, ms / double(dabs));
    std::fflush(stdout);
    CHECK(differ == 0);
    CHECK(over == 0);
}

} // namespace

TEST(mesh_ray_is_the_ray_at_the_dabbed_mesh) {
    const Mesh ring = makeTorus(640, 2.0f);
    for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Crease, BrushType::Pinch, BrushType::Flatten})
        for (const float radius : {0.08f, 0.25f, 0.5f}) against(ring, "ring", type, radius, 43, 0.0f, 1, 3);
    // Where the boxes grow most: many dabs to and fro over one place.
    for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Crease})
        // (The guard against boxes that are only an estimate is Standard at .08, looked at closely from dab 250. The .25 case does not catch those: at every 50th
        // dab it was green on them, and it is here for the shape only.)
        for (const float radius : {0.08f, 0.25f}) against(ring, "to and fro", type, radius, 600, 2.0f * radius, 50, 3, {}, {}, false, type == BrushType::Standard && radius == 0.08f ? 250 : 0);
    // A ring in folds: sheets behind one another along the line of sight, and steep flanks.
    Mesh folded = ring;
    for (size_t v = 0; v < folded.vertexCount(); ++v) {
        const glm::vec3 x = folded.positions[v];
        folded.positions[v] += folded.normals[v] * (0.06f * std::sin(40.0f * std::atan2(x.z, x.x)));
    }
    folded.recomputeAllNormals();
    for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Crease, BrushType::Pinch})
        for (const float radius : {0.08f, 0.25f}) against(folded, "folds", type, radius, 100, 0.0f, 10, 3);
    // Inverted: a pull that pushes, a plane filled from the other side.
    for (const BrushType type : {BrushType::Pinch, BrushType::Crease, BrushType::Clay, BrushType::Trim, BrushType::Standard, BrushType::SharpCrease})
        for (const float radius : {0.08f, 0.25f}) {
            std::printf("inverted: ");
            against(ring, "ring", type, radius, 43, 0.0f, 1, 3, {}, {}, true);
            std::printf("inverted: ");
            against(folded, "folds", type, radius, 100, 0.0f, 10, 3, {}, {}, true);
        }
    // Points held back: by a soft mask, by a hard one, and points that aren't there (a covered shell). Stripes across the stroke, some dabs wide.
    for (const Mesh* mesh : {&ring, static_cast<const Mesh*>(&folded)}) {
        const auto along = [mesh](uint32_t v) { return std::atan2(mesh->positions[v].z, mesh->positions[v].x); };
        const ScreenSculpt::Weight soft = [along](uint32_t v) { return 0.5f + 0.5f * std::sin(25.0f * along(v)); };
        const ScreenSculpt::Weight hard = [along](uint32_t v) { return std::sin(25.0f * along(v)) > 0.0f ? 1.0f : 0.0f; };
        const ScreenSculpt::Weight covered = [along](uint32_t v) { return std::sin(17.0f * along(v)) > 0.3f ? -1.0f : 1.0f; };
        const char* name = mesh == &ring ? "ring" : "folds";
        for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Crease}) {
            std::printf("soft mask: ");
            against(*mesh, name, type, 0.25f, 60, 0.0f, 10, 3, soft);
            std::printf("hard mask: ");
            against(*mesh, name, type, 0.25f, 60, 0.0f, 10, 3, hard);
            std::printf("covered: ");
            against(*mesh, name, type, 0.25f, 60, 0.0f, 10, 3, {}, covered);
            std::printf("soft mask and covered, to and fro: ");
            against(*mesh, name, type, 0.08f, 600, 0.16f, 100, 3, soft, covered);
        }
    }

}

// A plane's point as at() carries it against the same point through every dab, to the bit: past a dab's reach a mask's edge still turns a normal.
TEST(mesh_ray_points_are_carried_to_the_bit_at_a_masks_edge) {
    const Mesh start = makeTorus(640, 2.0f);
    BVH tree;
    tree.build(start);
    const ScreenSculpt::Weight soft = [&](uint32_t v) { return 0.5f + 0.45f * std::sin(60.0f * std::atan2(start.positions[v].z, start.positions[v].x)); };
    MeshRay ray;
    ray.begin(start, tree, soft);
    std::vector<ScreenSculpt::OnMesh> dabs;
    for (int k = 0; k < 48; ++k) { // sixteen at one place: a block's ball is just their reach
        const size_t v = size_t(k / 16) * start.vertexCount() / 7;
        DabParams p;
        p.center = start.positions[v], p.viewDir = -start.normals[v], p.radius = 0.5f, p.strength = 1.0f;
        ScreenSculpt::OnMesh d;
        d.kernel = PlaneKernel::forDab(BrushType::Clay, p, start.normals[v], start.positions[v]);
        dabs.push_back(d);
        ray.add(d);
    }
    size_t differ = 0, turned = 0;
    for (uint32_t v = 0; v < uint32_t(start.vertexCount()); ++v) {
        ScreenSculpt::Point p{start.positions[v], ScreenSculpt::Point{}.from, start.normals[v], soft(v), v, 0.0f};
        const glm::vec3 lean = weightLeans(start, soft, v);
        for (const ScreenSculpt::OnMesh& d : dabs) d.carry(p, 1.0f, lean);
        const MeshRay::At& at = ray.at(v);
        differ += std::memcmp(&at.x, &p.x, sizeof p.x) != 0 || std::memcmp(&at.normal, &p.normal, sizeof p.normal) != 0;
        turned += p.normal != start.normals[v] && p.x == start.positions[v];
    }
    std::printf("at(): %zu points, %zu differ, %zu turned without moving\n", start.vertexCount(), differ, turned);
    CHECK(differ == 0);
    CHECK(turned > 0);
}

// Every corner inside its node's box, and inside every box above, after 200 dabs of each brush both ways, the points' weights anywhere from 0 to 1.
TEST(mesh_ray_boxes_hold_every_corner) {
    const Mesh start = makeTorus(192, 2.0f);
    BVH tree;
    tree.build(start);
    const ScreenSculpt::Weight any = [](uint32_t v) { return float((uint64_t(v) * 0x9E3779B97F4A7C15ull >> 32) % 1001) / 1000.0f; };
    for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Flatten, BrushType::Trim, BrushType::Crease, BrushType::Pinch, BrushType::SharpCrease})
        for (const bool invert : {false, true}) {
            MeshRay ray;
            ray.begin(start, tree, any);
            for (int k = 0; k < 200; ++k) {
                const size_t v = size_t(k % 40) * 31;
                DabParams p;
                p.center = start.positions[v], p.viewDir = -start.normals[v], p.radius = k % 3 ? 0.2f : 0.45f, p.strength = 1.0f, p.invert = invert;
                p.strokeDelta = glm::vec3(0.0f, 0.0f, 1.0f);
                ScreenSculpt::OnMesh d;
                d.kernel = PlaneKernel::forDab(type, p, start.normals[v], start.positions[v]);
                ray.add(d);
            }
            const size_t out = ray.outside();
            std::printf("boxes: brush %d%s: %zu corners outside\n", int(type), invert ? " inverted" : "", out);
            CHECK(out == 0);
        }
}

// A dab's rule and what holds it, for the tests below; none: the round brush.
using Dress = std::function<std::shared_ptr<const ScreenSculpt::Rule>(ScreenSculpt::OnMesh&)>;

// Before a dab with a rule is added: what it finds out from the points under it, as ground() has it do.
static void onPlane(const Mesh& mesh, ScreenSculpt::OnMesh& d) {
    if (!d.rule) return;
    static std::vector<uint32_t> all;
    static std::vector<float> edges;
    all.resize(mesh.vertexCount()), edges.assign(mesh.vertexCount(), 0.01f);
    for (uint32_t v = 0; v < uint32_t(all.size()); ++v) all[v] = v;
    d.rule->onPlane(d, {.points = all, .places = mesh.positions, .normals = mesh.normals, .weights = {}, .edges = d.rule->edges ? std::span<const float>(edges) : std::span<const float>(), .dense = all.size(), .one = 1, .other = 1});
}

// How many corners lie outside their boxes after 200 dabs here and there, the points' weights anywhere from 0 to 1.
static size_t cornersOutside(BrushType type, bool invert, float focal, const Dress& dress) {
    static const Mesh start = makeTorus(192, 2.0f);
    static const BVH tree = [] { BVH t; t.build(start); return t; }();
    const ScreenSculpt::Weight any = [](uint32_t v) { return float((uint64_t(v) * 0x9E3779B97F4A7C15ull >> 32) % 1001) / 1000.0f; };
    MeshRay ray;
    ray.begin(start, tree, any);
    std::vector<std::shared_ptr<const ScreenSculpt::Rule>> held;
    for (int k = 0; k < 200; ++k) {
        const size_t v = size_t(k % 40) * 31;
        DabParams p;
        p.center = start.positions[v], p.viewDir = -start.normals[v], p.radius = k % 3 ? 0.2f : 0.45f, p.strength = 1.0f, p.invert = invert, p.focal = focal;
        p.strokeDelta = glm::vec3(0.0f, 0.0f, 1.0f);
        ScreenSculpt::OnMesh d;
        d.kernel = PlaneKernel::forDab(type, p, start.normals[v], start.positions[v]);
        if (dress) held.push_back(dress(d)), d.rule = held.back().get(), onPlane(start, d);
        ray.add(d);
    }
    return ray.outside();
}

// How many of the tree's nodes the pen's casts look at over 24 dabs along the ring.
static size_t nodesLooked(BrushType type, const Dress& dress) {
    static const Mesh start = makeTorus(640, 2.0f);
    static const BVH tree = [] { BVH t; t.build(start); return t; }();
    MeshRay ray;
    ray.begin(start, tree);
    std::vector<std::shared_ptr<const ScreenSculpt::Rule>> held;
    for (int k = 0; k < 24; ++k) {
        const float at = -0.4f + 0.04f * float(k);
        const glm::vec3 way(0.0f, -1.0f, 0.0f);
        RayHit hit;
        if (!ray.cast(glm::vec3(std::cos(at), 3.0f, std::sin(at)), way, hit)) continue;
        DabParams p;
        p.center = hit.position, p.viewDir = way, p.radius = 0.25f, p.strength = 0.5f, p.strokeDelta = glm::vec3(0.0f, 0.0f, 1.0f);
        ScreenSculpt::OnMesh d;
        d.kernel = PlaneKernel::forDab(type, p, hit.normal, hit.position);
        if (dress) held.push_back(dress(d)), d.rule = held.back().get(), onPlane(start, d);
        ray.add(d);
    }
    return ray.looked();
}

// An alpha that is white all over, whose corners reach past the brush's radius.
static std::shared_ptr<const ScreenSculpt::Rule> squareAlpha(ScreenSculpt::OnMesh&) {
    static const auto alpha = std::make_shared<const BrushAlpha>(BrushAlpha::square());
    ScreenAlpha shape;
    shape.alpha = alpha;
    ScreenSculpt::Dab laid;
    laid.radius = 40.0f;
    shapeDab(laid, shape, 500.0f);
    return laid.rule;
}

TEST(mesh_ray_boxes_hold_every_corner_under_an_alpha) {
    for (const BrushType type : {BrushType::Standard, BrushType::Clay, BrushType::Flatten, BrushType::Trim, BrushType::Crease, BrushType::Pinch, BrushType::SharpCrease})
        for (const bool invert : {false, true}) {
            const size_t out = cornersOutside(type, invert, -1.0f, squareAlpha); // (Falloff -1: flat to the corners)
            std::printf("boxes: an alpha, brush %d%s: %zu corners outside\n", int(type), invert ? " inverted" : "", out);
            CHECK(out == 0);
        }
}

// Lifts by `up` radii in the middle of the dab and says `said`.
struct Lifts : ScreenSculpt::Rule {
    float up = 0.06f;
    Lifts(float by, float said, bool only) { up = by, goes = said, upright = only; }
    glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
        return d.kernel.areaNormal * (d.kernel.sign * up * d.kernel.r * brushFalloff(glm::distance(p.x, d.kernel.center), d.kernel.r) * d.share);
    }
};

// What the pen's cast looks at after a few dabs. Taken for a rule nothing is known of, an alpha's boxes grew by its whole reach at every dab, and each cast went
// through all the model under them: 1.2 seconds a dab at 28 million triangles.
TEST(mesh_ray_a_rule_that_says_how_far_costs_no_more_looks_than_the_round_brush) {
    const size_t round = nodesLooked(BrushType::Standard, {}), alpha = nodesLooked(BrushType::Standard, squareAlpha);
    const auto lifts = [](float said, bool only) { return [=](ScreenSculpt::OnMesh&) { return std::make_shared<const Lifts>(0.03f, said, only); }; };
    const size_t upright = nodesLooked(BrushType::Standard, lifts(0.03f, true)), anyway = nodesLooked(BrushType::Standard, lifts(0.03f, false)), silent = nodesLooked(BrushType::Standard, lifts(-1.0f, false));
    std::printf("nodes looked at, 24 dabs: round %zu, an alpha %zu, a rule along the normal %zu, any way %zu, one that doesn't say %zu\n", round, alpha, upright, anyway, silent);
    CHECK(round > 0);
    CHECK(alpha <= 3 * round);
    CHECK(upright <= 3 * round);
    CHECK(anyway <= 3 * round);
    CHECK(silent > 3 * alpha); // (the fault this is here for)
}

// EVERY brush with a rule of its own says how far it moves a point, keeps to it, and costs the pen's cast no more than three times the round brush.
TEST(mesh_ray_every_brush_with_a_rule_says_how_far_and_keeps_to_it) {
    const size_t round = nodesLooked(BrushType::Standard, {});
    int seen = 0;
    for (int b = 0; b < int(BrushType::Count); ++b) {
        const BrushType type = BrushType(b);
        const ScreenSculpt::Rule* rule = ScreenSculpt::ruleOf(type);
        if (!rule) continue;
        ++seen;
        const Dress own = [rule](ScreenSculpt::OnMesh&) { return std::shared_ptr<const ScreenSculpt::Rule>(rule, [](const ScreenSculpt::Rule*) {}); };
        const size_t looks = nodesLooked(type, own), out = cornersOutside(type, false, 0.0f, own) + cornersOutside(type, true, 0.0f, own);
        std::printf("rule of brush %d: says %s, %zu corners outside, %zu nodes looked at (round %zu)\n", b, rule->says() ? "how far" : "NOTHING", out, looks, round);
        CHECK(rule->says());
        CHECK(out == 0);
        CHECK(looks <= 3 * round);
    }
    std::printf("%d brushes with a rule of their own\n", seen);
    // The check itself: one that keeps its word, one that goes farther than it says, one that goes aside and says it doesn't.
    const auto lifts = [](float by, float said) { return [=](ScreenSculpt::OnMesh&) { return std::make_shared<const Lifts>(by, said, true); }; };
    CHECK(cornersOutside(BrushType::Standard, false, 0.0f, lifts(0.05f, 0.05f)) == 0);
    CHECK(cornersOutside(BrushType::Standard, false, 0.0f, lifts(0.05f, 0.01f)) > 0);
    struct Aside : ScreenSculpt::Rule {
        Aside() { goes = 0.05f, upright = true; }
        glm::vec3 offset(const ScreenSculpt::OnMesh& d, const ScreenSculpt::Point& p) const override {
            const glm::vec3 n = d.kernel.areaNormal, side = glm::normalize(glm::cross(n, std::abs(n.x) < 0.9f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0)));
            return side * (0.05f * d.kernel.r * brushFalloff(glm::distance(p.x, d.kernel.center), d.kernel.r));
        }
    };
    CHECK(cornersOutside(BrushType::Standard, false, 0.0f, [](ScreenSculpt::OnMesh&) { return std::make_shared<const Aside>(); }) > 0);
}

// Clay built up on one place at full Intensity: points it brought up from deep below its plane are still measured by where they began.
TEST(mesh_ray_boxes_hold_every_corner_of_clay_on_one_place) {
    const Mesh start = makeTorus(192, 2.0f);
    BVH tree;
    tree.build(start);
    for (const bool invert : {false, true})
        for (const float radius : {0.2f, 0.45f, 0.8f}) {
            MeshRay ray;
            ray.begin(start, tree);
            DabParams p;
            p.center = start.positions[777], p.viewDir = -start.normals[777], p.radius = radius, p.strength = 1.0f, p.invert = invert;
            p.strokeDelta = glm::vec3(0.0f, 0.0f, 1.0f);
            ScreenSculpt::OnMesh d;
            d.kernel = PlaneKernel::forDab(BrushType::Clay, p, start.normals[777], start.positions[777]);
            for (int k = 0; k < 200; ++k) ray.add(d);
            const size_t out = ray.outside();
            std::printf("boxes: clay on one place%s, radius %.2f: %zu corners outside\n", invert ? " inverted" : "", radius, out);
            CHECK(out == 0);
        }
}

// A rule reads Point::from as the place where the stroke found the point: so it is, asked for a picture's point without moving it and moved dab after dab.
TEST(screen_sculpt_a_rules_from_is_the_strokes_start) {
    struct Away : ScreenSculpt::Rule { // half a step along x, and as far again as the point has come
        glm::vec3 offset(const ScreenSculpt::OnMesh&, const ScreenSculpt::Point& p) const override { return glm::vec3(0.01f, 0.0f, 0.0f) + (p.x - p.from); }
    } rule;
    DabParams p;
    p.center = glm::vec3(0.0f), p.viewDir = glm::vec3(0.0f, 0.0f, -1.0f), p.radius = 1.0f, p.strength = 1.0f;
    p.strokeDelta = glm::vec3(1.0f, 0.0f, 0.0f);
    ScreenSculpt::OnMesh d;
    d.kernel = PlaneKernel::forDab(BrushType::Standard, p, {0.0f, 0.0f, 1.0f}, glm::vec3(0.0f));
    d.rule = &rule;
    ScreenSculpt::Point q;
    glm::vec3 by(0.0f);
    CHECK(d.offset(q, by));
    CHECK(by == glm::vec3(0.01f, 0.0f, 0.0f));
    CHECK(d.take(q, false));
    CHECK(d.take(q, false));
    CHECK(std::abs(q.x.x - 0.03f) < 1e-6f); // (0.01, then 0.01 and the 0.01 it had come)
    CHECK(q.from == glm::vec3(0.0f));
}
