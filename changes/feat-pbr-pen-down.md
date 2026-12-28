---
changed: In the PBR view, and with shadows on in a Lit Sphere view, shadows and ambient occlusion follow the surface while the pen is down.
---
- render/Occlusion: the picture is held without the pass; the pass runs on what is shown with the moved depths.
- A move counts where it covers 3 x 3 pixels; only the reach of moved boxes is worked out anew; the view is copied when a picture is taken.
- "Too slow" goes by the frame's own work and is tried again on another model, window size or after a minute.
