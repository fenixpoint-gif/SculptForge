// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/StampPack.h"

#include "core/BigImage.h"
#include "core/Image.h"
#include "core/Sculpt.h"

#include <algorithm>
#include <cmath>
#include <functional>

namespace sf {

float StampPack::row(int width, int height, float wrap, size_t most, const std::function<float(int, int)>& value) {
    const size_t start = (values_.size() + kStart - 1) / kStart * kStart, n = size_t(width) * size_t(height);
    if (width <= 0 || height <= 0 || start + n > most) return kNone;
    values_.resize(start + n, 0);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) values_[start + size_t(y) * size_t(width) + size_t(x)] = uint16_t(std::lround(std::clamp(value(x, y), 0.0f, 1.0f) * 65535.0f));
    rows_.push_back({float(start / kStart), float(width), float(height), wrap});
    return float(rows_.size() - 1);
}

// The level BrushAlpha::sample would read, its scale and negative taken. (A map with values outside 0..1 is cut before it is read between texels, not after.)
float StampPack::pattern(const BrushAlpha& a, float footprint, size_t most) {
    const float wrap = float(std::clamp(a.tileX, 1, 255) + 256 * std::clamp(a.tileY, 1, 255));
    if (a.tiled()) footprint *= float(std::max(a.tileX, a.tileY));
    const TiledChannel* level = nullptr;
    if (a.full && footprint > 0.0f) {
        const float texels = footprint * 0.5f * float(a.full->width());
        const int n = texels <= 1.0f ? 0 : int(std::ceil(std::log2(texels)));
        level = n == 0 ? a.full.get() : size_t(n) <= a.mips.size() ? a.mips[size_t(n) - 1].get() : nullptr;
    }
    const std::array<const void*, 2> key{level ? static_cast<const void*>(level) : a.values.data(), reinterpret_cast<const void*>(uintptr_t(wrap) * 2 + (a.inverted ? 1 : 0))};
    if (const auto it = made_.find(key); it != made_.end()) return it->second;
    const float at = level ? row(level->width(), level->height(), wrap, most, [&](int x, int y) {
        const float c = std::clamp(level->texel(x, y) * a.fullScale + a.fullBias, 0.0f, 1.0f);
        return a.inverted ? 1.0f - c : c;
    }) : row(a.width, a.height, wrap, most, [&](int x, int y) { return a.values[size_t(y) * size_t(a.width) + size_t(x)]; });
    if (at != kNone) made_[key] = at;
    return at;
}

float StampPack::stencil(const ScreenAlpha& shape, size_t most) {
    for (const auto& [s, at] : stencils_)
        if (s.stencil == shape.stencil && s.viewProj == shape.viewProj && s.canvasAspect == shape.canvasAspect) return at;
    const Stencil& st = *shape.stencil;
    const size_t before = values_.size(), rowsBefore = rows_.size();
    float first = kNone;
    const size_t levels = 1 + (st.mips ? st.mips->size() : 0);
    for (size_t l = 0; l < levels; ++l) {
        const Image& img = l == 0 ? *st.image : (*st.mips)[l - 1];
        const float at = row(img.width, img.height, 0.0f, most, [&](int x, int y) {
            const uint8_t* p = img.rgba.data() + (size_t(y) * size_t(img.width) + size_t(x)) * 4;
            const float light = (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) / 255.0f;
            return (st.invert ? 1.0f - light : light) * (float(p[3]) / 255.0f);
        });
        if (at == kNone) {
            values_.resize(before), rows_.resize(rowsBefore);
            return kNone;
        }
        if (l == 0) first = at;
    }
    // canvas = ((ndc.x + 1) / 2, (1 - ndc.y) / 2), then Stencil::imageCoord: both keep straight lines, so one matrix of three rows and a division do it.
    const auto line = [&](int i) { return glm::vec4(shape.viewProj[0][i], shape.viewProj[1][i], shape.viewProj[2][i], shape.viewProj[3][i]); };
    const glm::vec4 X = line(0), Y = line(1), W = line(3);
    const float c = std::cos(st.angle), s = std::sin(st.angle);
    const glm::vec4 dx = (0.5f * X + (0.5f - st.center.x) * W) * shape.canvasAspect, dy = -0.5f * Y + (0.5f - st.center.y) * W;
    const float result = float(rows_.size());
    rows_.push_back((c * dx - s * dy) / (st.size * st.aspect()) + 0.5f * W);
    rows_.push_back((s * dx + c * dy) / st.size + 0.5f * W);
    rows_.push_back(W);
    rows_.push_back({first, float(levels - 1), (st.tile ? 1.0f : 0.0f) + (st.outsideSculpts ? 2.0f : 0.0f), st.size});
    rows_.push_back({st.aspect(), 1.0f / float(st.image->width), 1.0f / float(st.image->height), 0.0f});
    stencils_.emplace_back(shape, result);
    return result;
}

bool StampPack::add(const ScreenSculpt::OnMesh& d, const ScreenAlpha& shape, float stencilEach, size_t most, Two& out) {
    const float r = d.kernel.r;
    out = {glm::vec4(glm::vec3(d.own), 1.0f / (r * std::clamp(shape.width, 0.1f, 1.0f))), glm::vec4(kNone, kNone, d.own.w * stencilEach, d.own.w * r)};
    if (shape.shaped()) {
        if ((out[1].x = pattern(*shape.alpha, d.own.w * kAlphaReach, most)) == kNone) return false;
        if (shape.alpha->full) held_.push_back(shape.alpha); // (the pool's alphas are shared: a dab more is a pointer more)
        else if (held_.empty() || held_.back() != shape.alpha) held_.push_back(shape.alpha);
    }
    if (shape.stencil && shape.stencil->active() && shape.stencil->size > 0.0f && (out[1].y = stencil(shape, most)) == kNone) return false;
    return true;
}

namespace {

float grey(const StampPack& p, const glm::vec4& c, glm::vec2 uv, bool wrap) { // uv: 0..1, v down
    const int w = int(c.y), h = int(c.z);
    const float x = uv.x * c.y - 0.5f, y = uv.y * c.z - 0.5f, x0 = std::floor(x), y0 = std::floor(y), fx = x - x0, fy = y - y0;
    const size_t start = size_t(c.x) * size_t(StampPack::kStart);
    const auto at = [&](int i, int j) {
        i = wrap ? ((i % w) + w) % w : std::clamp(i, 0, w - 1), j = wrap ? ((j % h) + h) % h : std::clamp(j, 0, h - 1);
        return float(p.values()[start + size_t(j) * size_t(w) + size_t(i)]) / 65535.0f;
    };
    const int i = int(x0), j = int(y0);
    return glm::mix(glm::mix(at(i, j), at(i + 1, j), fx), glm::mix(at(i, j + 1), at(i + 1, j + 1), fx), fy);
}

float through(const StampPack& p, int row, const glm::vec3& x, float spacing) {
    const auto& R = p.rows();
    const glm::vec4 at(x, 1.0f), s = R[size_t(row) + 3], t = R[size_t(row) + 4];
    const float w = glm::dot(R[size_t(row) + 2], at);
    if (w <= 1e-8f) return 0.0f;
    glm::vec2 uv(glm::dot(R[size_t(row)], at) / w, glm::dot(R[size_t(row) + 1], at) / w);
    const bool tile = s.z == 1.0f || s.z == 3.0f;
    float open = 0.0f;
    if (!tile) {
        const glm::vec2 in = glm::clamp(uv, glm::vec2(0.0f), glm::vec2(1.0f));
        if (uv != in) {
            if (s.z < 2.0f) return 0.0f;
            const float o = std::clamp(glm::length(glm::vec2((uv.x - in.x) * t.x, uv.y - in.y)) * s.w / kStencilEdgeFeather, 0.0f, 1.0f);
            open = o * o * (3.0f - 2.0f * o);
            if (open >= 1.0f) return 1.0f;
            uv = in;
        }
    }
    float v;
    if (spacing > 1.5f) { // Stencil::disc
        const glm::vec4 c = R[size_t(s.x + std::clamp(std::floor(std::log2(spacing / 4.0f)), 0.0f, s.y))];
        const glm::vec2 px(0.5f * spacing * t.y, 0.5f * spacing * t.z);
        v = 4.0f * grey(p, c, uv, tile);
        for (int i = 0; i < 8; ++i) {
            const float a = float(i) * 0.785398163f, b = a + 0.392699082f;
            v += 2.0f * grey(p, c, uv + 0.5f * px * glm::vec2(std::cos(a), std::sin(a)), tile) + grey(p, c, uv + px * glm::vec2(std::cos(b), std::sin(b)), tile);
        }
        v /= 28.0f;
    } else v = grey(p, R[size_t(s.x)], uv, tile);
    return glm::mix(v, 1.0f, open);
}

} // namespace

float stampAt(const StampPack& pack, const StampPack::Two& two, const glm::vec3& x, const glm::vec3& o, const glm::vec3& N, float r, float focal) {
    const float power = focal != 0.0f ? std::exp2(2.0f * std::clamp(focal, -1.0f, 1.0f)) : 1.0f;
    const auto falloff = [&](float far) { // brushFalloff, 0 outside
        const float u = std::clamp(1.0f - far, 0.0f, 1.0f), g = power == 1.0f ? u : std::pow(u, power);
        return g * g * (3.0f - 2.0f * g);
    };
    float f;
    if (two[1].x >= 0.0f) {
        const glm::vec3 top(two[0]), right = glm::cross(top, N);
        const glm::vec2 at(glm::dot(o, right) * two[0].w, glm::dot(o, top) / r);
        if (std::abs(at.x) > 1.0f || std::abs(at.y) > 1.0f) return 0.0f;
        const glm::vec4 c = pack.rows()[size_t(two[1].x)];
        glm::vec2 uv(at.x * 0.5f + 0.5f, 0.5f - at.y * 0.5f);
        const float down = std::floor(c.w / 256.0f);
        const glm::vec2 tiles(c.w - 256.0f * down, down);
        if (tiles.x > 1.0f || tiles.y > 1.0f) { // (BrushAlpha::sample counts them from the bottom up)
            const glm::vec2 t(uv.x * tiles.x, (1.0f - uv.y) * tiles.y);
            uv = glm::vec2(t.x - std::floor(t.x), 1.0f - (t.y - std::floor(t.y)));
        }
        const float round = falloff(glm::length(at) / kAlphaReach);
        f = grey(pack, c, uv, false) * (focal < 0.0f ? round + (1.0f - round) * std::min(-focal, 1.0f) : round);
    } else f = falloff(glm::length(o) / r);
    return f > 0.0f && two[1].y >= 0.0f ? f * through(pack, int(two[1].y), x, two[1].z) : f;
}

} // namespace sf
