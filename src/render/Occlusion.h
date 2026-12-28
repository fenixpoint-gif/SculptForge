// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// View shadows and ambient occlusion (owner 11-13): one pass over the drawn view, after it is resolved, that darkens
// it by how hidden each point is from the light around it (ambient occlusion, sampled in a disc around the point in
// the view's depth) and from the key light (a ray marched towards the light through the same depth: cast shadows,
// the nose on the cheek and the brow over the eyes). Both are worked out at half resolution, blurred with a
// depth-aware filter (Softness), and multiplied into the colour at full resolution.
//
// Traced in the view's depth rather than drawn from the light into a shadow map: the key light turns with the
// view, so a shadow map would draw the whole scene a second time every frame the view moves (twice the 104M
// micro triangles of the benchmark); this costs the view's pixels, never the mesh. What it can't see (an occluder
// off screen or hidden behind another surface) casts nothing.
#pragma once

#include "render/GL.h"

#include <glm/glm.hpp>

namespace sf {

struct OcclusionParams {
    bool ao = false, shadows = false;
    float aoStrength = 0.8f;  // 0..1: how dark full occlusion gets
    float aoSoftness = 0.4f;   // 0..1: the blur's width
    float aoRadius = 0.1f;     // view-space units: how far around a point occluders count
    glm::vec3 light{0.0f, 0.0f, 1.0f}; // view space, towards the key light
    float shadowDarkness = 0.6f;       // 0..1: the share of the light a shadow takes away
    float shadowSoftness = 0.35f;      // 0..1: penumbra width
    float shadowLength = 0.5f;         // view-space units the ray marches
    float thickness = 0.1f;            // view-space units: how thick a surface in the depth is assumed to be
    float depthRange = 10.0f;          // view-space distance past everything drawn (packs the half-res depth)
    float reach = 0.0f;                // target pixels a shadow or the occlusion can reach from what casts it
};

class OcclusionPass {
public:
    ~OcclusionPass();
    void release();
    // Darkens the resolved view `resolveFbo` (single-sample colour, `width` x `height`) by `p`, reading the depth of
    // `drawFbo` (the view's target, any sample count). `proj` and `viewport` (x, y, w, h in target pixels) as the frame
    // drew them. False when it couldn't (unsupported here: the view stays as it was, and later calls return false).
    bool apply(const OcclusionParams& p, GLuint drawFbo, GLuint resolveFbo, int width, int height, const glm::mat4& proj,
               const glm::vec4& viewport);
    bool failed() const { return failed_; }

    // For a held picture (render/PictureSurface.h), which is taken without the pass so that the pass can run on the points as they move:
    // keep() right after apply() sets the view it was given aside, unkept() puts that colour back into a view (to hold it), relight() runs
    // the pass on what is shown. With nothing moved it has apply()'s own colour and depth: the same bits as the view at rest.
    bool keep(GLuint resolveFbo, int width, int height); // false: apply()'s last view wasn't this one
    bool unkept(GLuint resolveFbo, int width, int height) const;
    struct Moved {
        GLuint view = 0;                   // the picture as shown, without the pass (framebuffer, the kept size, single sample)
        GLuint drawn = 0, depth = 0;       // what has been drawn anew over it (alpha > 0.7: that depth counts), within `boxes`
        GLuint held = 0;                   // the picture's own depths as taken
        GLuint behind = 0;                 // the depths of the other Parts, or 0: a point that has sunk behind one shows that one
        glm::ivec4 boxes[2]{};             // x0, y0, x1, y1 in target pixels, y up; empty ones skipped
        bool changed = true;               // something is drawn anew since the last relight()
    };
    GLuint relight(const OcclusionParams& p, const Moved& m, const glm::mat4& proj, const glm::vec4& viewport); // the framebuffer to show, or 0

private:
    bool ensure(int width, int height);
    bool programs();
    // The pass itself: `facing` the view's colour as drawn (alpha = the facing), `taken` 0 or the depths that colour was drawn with (where
    // `depth` differs from them the facing comes from the depths' own normal).
    void run(const OcclusionParams& p, GLuint depth, GLuint facing, GLuint taken, GLuint target, int width, int height, const glm::mat4& proj, const glm::vec4& viewport,
             const glm::ivec4* within = nullptr); // x0, y0, x1, y1: the pixels to work out, else the whole viewport
    GLuint occProg_ = 0, blurProg_ = 0, compProg_ = 0, vao_ = 0;
    GLuint depthFbo_ = 0, depth_ = 0, colorFbo_ = 0, color_ = 0;
    GLuint halfFbo_[2] = {}, half_[2] = {};
    int w_ = 0, h_ = 0;
    GLuint mergeProg_ = 0;
    GLuint keptFbo_[3] = {}, kept_[2] = {}, keptDepth_ = 0; // the view without the pass and its depths, as taken; [2]'s depths: as they are now
    GLuint movedDepth_ = 0;
    int keptW_ = 0, keptH_ = 0;
    GLuint appliedTo_ = 0; // the view apply() ran on last
    bool whole_ = true;    // relight(): nothing of this picture's is worked out yet
    glm::ivec4 last_[2]{}; // its boxes the last time
    bool failed_ = false;
};

} // namespace sf
