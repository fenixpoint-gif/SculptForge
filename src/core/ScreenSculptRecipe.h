// SculptForge - open source digital sculpting
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A recipe brush for a stroke on the picture (core/ScreenSculpt.h): the formula of Sculptor::dabRecipeSingle for one point.
#pragma once

#include "core/BrushRecipe.h"
#include "core/ScreenSculpt.h"

#include <memory>

namespace sf {

// The rule to put on every dab of a stroke (Dab::rule). Null: the recipe needs something this does not do yet (pinch, drag or smooth,
// Inflate, an alpha, a cavity mask, a locked or crisp plane, the Connected or View falloff options): that stroke stays with the brush on the mesh.
struct ScreenAlpha;

// `shape`: the alpha this dab has and how it lies (core/ScreenAlpha.h); null: the round tip.
std::shared_ptr<const ScreenSculpt::Rule> screenRecipeRule(const BrushRecipe& recipe, const ScreenAlpha* shape = nullptr);

} // namespace sf
