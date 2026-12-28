// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Alphas, the Stencil and Roll for strokes on the picture (ScreenFirst.cpp): what dabAt does with them for a dab on the mesh, in its order, so the
// stamps turn, jitter and pick from the pool the same way.
#include "app/App.h"

#include "core/ScreenSculptRecipe.h"
#include "core/ScreenAlpha.h"

#include <algorithm>

namespace sf {

bool App::screenFirstShaped() const { return !doc_.brushAlpha.empty() || (alphaPool_ && !alphaPool_->empty()) || rollStroke_ || doc_.stencil.active(); }

// The brush's alpha and the Stencil as they are now, kept with the dabs: the stroke may wait for the mesh while another one is picked.
void App::screenFirstTakeAlpha() {
    BrushAlpha::finishCreature(doc_.brushAlpha, true); // (picked a moment ago: the full alpha, never its tile)
    strokeAlpha_ = nullptr;
    if (!doc_.brushAlpha.empty())
        if (!(strokeAlpha_ = BrushAlpha::shared(doc_.brushAlpha))) strokeAlpha_ = std::make_shared<const BrushAlpha>(doc_.brushAlpha);
    pictureStencil_ = doc_.stencil.active() ? std::make_shared<const Stencil>(doc_.stencil) : nullptr;
}

// `d` gets the alpha turned by `angle` (0: its top at the top of the screen) and the Stencil.
void App::screenFirstShape(ScreenSculpt::Dab& d, std::shared_ptr<const BrushAlpha> alpha, float angle, float width) {
    const Camera cam = partCamera();
    const CanvasRect c = canvasRect();
    ScreenAlpha shape;
    shape.alpha = std::move(alpha);
    shape.up = cam.rotate(glm::vec3(-std::sin(angle), std::cos(angle), 0.0f));
    shape.width = width;
    shape.stencil = pictureStencil_;
    shape.viewProj = cam.projection() * cam.view();
    shape.canvasAspect = c.h > 0.0f ? c.w / c.h : 1.0f;
    d.share = 1.0f; // (whole dabs, as far apart as on the mesh: many small shares would smear the pattern)
    if (picture_->recipe) d.rule = screenRecipeRule(*picture_->recipe, &shape); // (a recipe weighs the alpha in its own formula)
    else shapeDab(d, std::move(shape), picture_->pic.height());
    lastDabAngle_ = angle;
}

// One dab of a stroke at window place `path`, or a tile of Roll. `turn`: what the stroke type turned it by already (Spray).
void App::screenFirstStamp(ScreenSculpt::Dab& d, glm::vec2 path, float pressure, float turn) {
    const bool first = picture_->pic.dabs() == 0;
    if (first) {
        screenFirstTakeAlpha();
        alphaRake_.reset(path);
        alphaSeed_ = 0x9e3779b9u + 0x632be5abu * ++alphaStrokeSerial_;
    }
    std::shared_ptr<const BrushAlpha> alpha = strokeAlpha_;
    if (alphaPool_ && !alphaPool_->empty()) alpha = alphaPool_->pick(alphaSeed_);
    alphaRake_.update(path);
    float width = 1.0f;
    if (pictureTile_) { // (dabAt: whole and square, along the path, as wide as pressure says)
        turn += pictureTileAngle_ + glm::radians(alphaOptions_.angle);
        d.focal = -1.0f;
        d.radius = radiusPx_ * (canvasRect().h > 0.0f ? picture_->pic.height() / canvasRect().h : 1.0f);
        if (!alpha || alpha->empty()) {
            static const auto band = std::make_shared<const BrushAlpha>(BrushAlpha::band());
            alpha = band;
        }
        if (alphaOptions_.rollWidth) width = rollWidthFor(pressure);
    } else {
        turn += alphaDabAngle(alphaOptions_, alphaRake_, alphaSeed_);
        const AlphaDabJitter j = alphaDabJitter(alphaOptions_, alphaSeed_);
        d.radius *= j.scale;
        d.x += j.offset.x * d.radius, d.y += j.offset.y * d.radius;
    }
    if (first && pictureStencil_) { // (a stroke that starts where the image is dark or off it: dabAt's hint)
        const CanvasRect c = canvasRect();
        const glm::vec2 at((path.x - c.x) / std::max(c.w, 1.0f), (path.y - c.y) / std::max(c.h, 1.0f));
        glm::vec2 uv;
        const bool on = pictureStencil_->imageCoord(at, c.h > 0.0f ? c.w / c.h : 1.0f, uv);
        if (on ? pictureStencil_->value(uv) < 0.05f : !pictureStencil_->outsideSculpts)
            status_ = on ? "Stencil on: only its light parts (X removes it)" : "Stencil blocks outside: set to Sculpt";
    }
    screenFirstShape(d, std::move(alpha), turn, width);
}

// Roll: the last tile, when half a tile or more is left (or the only one: a click).
void App::rollLastTile() {
    if (!rollTiler_.active()) return;
    rollScratch_.clear();
    rollTiler_.end(lastX_, lastY_, lastStrokePressure_, rollTilePx(radiusPx_), rollScratch_);
    for (const PathDab& d : rollScratch_) queueDab(d);
    rollScratch_.clear();
}

} // namespace sf
