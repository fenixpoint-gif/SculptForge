---
changed: On heavy models, strokes with an alpha, with the Stencil or with Roll now use the new engine too, with the Standard and Clay brushes. Each stamp lies where it lay before. Please try your own alphas and tell us if a pattern looks different.
---
- core/ScreenAlpha: an alpha and the Stencil as a rule each dab brings along, in the round falloff's place; app/ScreenFirstAlpha.cpp: the turn, jitter, pool and Roll's tiles, as the brush on the mesh has them.
- Stamps are laid whole at the brush's usual spacing, never by shares of a dab.
- If the view is turned before a stamped stroke is on the mesh, that stroke shows once it is.
- ui_picture_stroke_stamps plays each on the picture and with the brush on the mesh, compares them, and checks undo.
