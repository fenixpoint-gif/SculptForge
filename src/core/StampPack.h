// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A stamped dab (core/ScreenAlpha.h) as numbers a shader reads: how much of the dab a place takes, its alpha, falloff and Stencil in one. The push, pull and
// pinch that share goes into stay ScreenSculpt::packed()'s. stampAt() is the shader's text (render/StampShader.h) on the CPU: keep the two in step.
#pragma once

#include "core/ScreenAlpha.h"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace sf {

// The patterns the dabs of a picture (or of the strokes that wait) read, each level once: grey values of 16 bits in one row, and what tells where they lie.
class StampPack {
public:
    static constexpr float kNone = -1.0f;
    static constexpr int kStart = 4096; // a pattern begins at a multiple of so many values: its number then fits a float exactly
    using Two = std::array<glm::vec4, 2>;
    // The dab's own two texels. `d.own` must be there (OnMesh, after onPlane). False: more values than `most` (the card's), nothing changed for this dab.
    bool add(const ScreenSculpt::OnMesh& d, const ScreenAlpha& shape, float stencilEach, size_t most, Two& out);
    // One texel a pattern (start / kStart, width, height, tiles across + 256 x tiles down), five a Stencil: image coordinates from a place, three rows (u, v, w),
    // then (its first level's row, how many more there are, 1 tiled + 2 sculpts outside, size), (aspect, inverse size of a pixel across and down, 0).
    const std::vector<glm::vec4>& rows() const { return rows_; }
    const std::vector<uint16_t>& values() const { return values_; }
    void clear() { *this = {}; }

private:
    float pattern(const BrushAlpha& a, float footprint, size_t most);
    float stencil(const ScreenAlpha& shape, size_t most);
    float row(int width, int height, float wrap, size_t most, const std::function<float(int, int)>& value);
    std::vector<glm::vec4> rows_;
    std::vector<uint16_t> values_;
    std::map<std::array<const void*, 2>, float> made_;    // (the values' own address and the level's: a turned or resized dab reads the same)
    std::vector<std::shared_ptr<const void>> held_;       // ... kept, so that no address comes twice
    std::vector<std::pair<ScreenAlpha, float>> stencils_; // (each view and placement its own)
};

// The share of a dab at `x`, 0..1. `N`: its plane's normal; `o`: from its middle; `r`: its radius; `power`: 2^(2 Falloff), `focal`: Falloff.
float stampAt(const StampPack& pack, const StampPack::Two& two, const glm::vec3& x, const glm::vec3& o, const glm::vec3& N, float r, float focal);

} // namespace sf
