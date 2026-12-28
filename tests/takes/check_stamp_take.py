#!/usr/bin/env python3
# ui_picture_stroke_stamps, ui_picture_stroke_stamps_clay: strokes with an alpha, the Stencil and Roll in the app's own loop (the only one that paints on the picture), once
# on the picture and once with the brush on the mesh. Every stroke must go on the picture, leave what the brush leaves, and undo exactly.
#   check_stamp_take.py APP OUT_DIR [clay]
import array, glob, os, shutil, subprocess, sys

app, root = sys.argv[1], sys.argv[2]
shutil.rmtree(root, ignore_errors=True)
fails = []

START = ["run ui_look look=classic layout=classic", "run new_sphere subdivisions=7", "camera 0 0", "key f", "wait_idle 30", "brush_size 40", "wait 1"]
DONE = ["wait_value picture_strokes_waiting == 0 60", "wait_value stroke_draining == 0 60", "wait_idle 30"]
LINE = "drag_frames 0.32 0.45 0.50 0.56 12 "
FRONT = "drag_frames 0.42 0.46 0.57 0.53 12 "  # (where the ball faces the eye)
# name, how the brush is set, the strokes (and what comes between them), how it is put back
CASES = [
    ("alpha", ["run brush_set_alpha name=scales"], [LINE + "a"], []),
    ("turned", ["run brush_alpha_options follow_stroke=true angle=30"], [LINE + "b"], ["run brush_alpha_options follow_stroke=false angle=0"]),
    ("stencil", ["run stencil_load alpha=true reset=true", "run brush_set_alpha name=round"], [LINE + "c"], ["run stencil_set visible=false"]),
    ("roll", ["run brush_set_alpha name=scales", "run brush_alpha_options roll=true"], [LINE + "d"], []),
    ("rollclick", [], ["drag_frames 0.42 0.50 0.421 0.50 2 e"], []),  # (its only tile is laid as the pen lifts)
    ("rollfront", [], [FRONT + "i"], []),
    ("rollround", ["run brush_set_alpha name=round"], [LINE + "f"], []),
    ("rollroundfront", [], [FRONT + "j"], ["run brush_alpha_options roll=false"]),
    ("carved", ["run brush_set_alpha name=scales"], ["hold alt", LINE + "k", "hold none"], []),
    # another alpha is picked while the first stroke may still be on its way to the mesh: each keeps its own
    ("two", ["run brush_set_alpha name=scales"], ["drag_frames 0.32 0.40 0.45 0.40 8 g", "run brush_set_alpha name=square", "drag_frames 0.34 0.62 0.47 0.62 8 h"], []),
    # plain strokes and stamped ones by turns: the card moves the picture under the one, the processor under the other, never both on one picture
    ("mixed", ["run brush_set_alpha name=round"], ["drag_frames 0.34 0.38 0.47 0.40 8 m", "run brush_set_alpha name=scales", "drag_frames 0.34 0.44 0.47 0.46 8 n",
                                                   "run brush_set_alpha name=round", "drag_frames 0.34 0.50 0.47 0.52 8 o"], []),
]
CLAY = [  # (it takes an alpha and Roll as well)
    ("clay", ["key 2", "wait 0.3", "run brush_set_alpha name=scales"], [LINE + "p"], []),
    ("claycarved", [], ["hold alt", LINE + "q", "hold none"], []),
    ("clayroll", ["run brush_alpha_options roll=true"], [LINE + "r"], ["run brush_alpha_options roll=false"]),
]
if sys.argv[3:] == ["clay"]:
    CASES = CLAY
STROKES = sum(1 for c in CASES for s in c[2] if s.startswith("drag_frames"))


def beside(step):  # the same drag half a pixel over: how far today's brush is from itself then
    w = step.split()
    return " ".join([w[0]] + [f"{float(v) + 0.5 / (1280, 720)[i % 2]:.6f}" for i, v in enumerate(w[1:5])] + w[5:])


def play(which, picture, over=False):
    out = os.path.join(root, which)
    user = os.path.join(out, "user")
    os.makedirs(user)
    lines = START[:1] + ([] if picture else ["key x"]) + START[1:]  # (SF_SCREEN_FIRST=1 starts without a mirror)
    for name, put, strokes, back in CASES:
        lines += put + ["wait 0.3", f"run export_ply path={name}-before.ply", "wait_idle 30"] + [beside(s) if over and s.startswith("drag_frames") else s for s in strokes] + DONE
        lines += [f"run export_ply path={name}-after.ply", "wait_idle 30"]
        lines += ["key ctrl+z"] * sum(1 for s in strokes if s.startswith("drag_frames")) + DONE
        lines += [f"run export_ply path={name}-undone.ply", "wait_idle 30"] + back
    take = os.path.join(out, "take.sfui")
    with open(take, "w") as f:
        f.write("\n".join(lines) + "\n")
    env = dict(os.environ, SF_NO_UPDATE_CHECK="1", SF_ISOLATE="1", SF_USER_DATA_DIR=user, SF_SCREEN_FIRST="1" if picture else "0",
               SF_SCREEN_FIRST_VERTICES="1000", SF_PICTURE_SOFTWARE="1", SF_STROKE_BACKLOG="0", SF_TAKE_TESTS="1")
    run = subprocess.run([app, "--benchmark-script", take, "--size", "1280x720", "--benchmark-out", os.path.join(out, "take.csv"),
                          "--benchmark-no-video", "--log-dir", out], cwd=out, env=env, capture_output=True, text=True, timeout=400)
    text = run.stdout + run.stderr
    fails.extend(f"{which}: {line}" for line in text.splitlines() if line.startswith("FAIL"))
    if run.returncode != 0:
        fails.append(f"{which}: exit code {run.returncode}:\n{text[-3000:]}")
    log = "".join(open(f, errors="replace").read() for f in glob.glob(os.path.join(out, "*.log")))
    laid = sum(1 for line in log.splitlines() if "picture stroke:" in line and " dabs (" in line)
    if laid != (STROKES if picture else 0) or (picture and ("not this one" in log or "the mesh takes this stroke" in log)):
        fails.append(f"{which}: {laid} of {STROKES} strokes were laid from the picture; see the log in {out}")

    if picture and "moved by the processor" not in log:  # (the card has no formula for a stamp: the stroke wouldn't show under the pen)
        fails.append(f"{which}: no stroke's picture was moved by the processor; see the log in {out}")

    def read(name):
        path = os.path.join(out, name + ".ply")
        return open(path, "rb").read() if os.path.exists(path) else b""

    return read


def places(ply):  # x y z of each point (a binary PLY: 4-byte numbers and bytes, x y z first)
    head, body = ply.split(b"end_header\n", 1)
    count = size = 0
    vertex = False
    for line in head.decode().splitlines():
        w = line.split()
        if w[:1] == ["element"]:
            vertex = w[1] == "vertex"
            count = int(w[2]) if vertex else count
        elif w[:1] == ["property"] and vertex:
            size += {"float": 4, "float32": 4, "int": 4, "uint": 4, "uchar": 1, "uint8": 1}[w[1]]
    assert b"binary_little_endian" in head and count > 0
    raw = b"".join(body[i * size:i * size + 12] for i in range(count))
    return array.array("f", raw)


def moved(a, b):
    return [((a[i] - b[i]) ** 2 + (a[i + 1] - b[i + 1]) ** 2 + (a[i + 2] - b[i + 2]) ** 2) ** 0.5 for i in range(0, len(a), 3)]


def line(p, share):
    return p[int(share * (len(p) - 1))]


picture, mesh, shifted = play("picture", True), play("mesh", False), play("shifted", False, True)
for name, *_ in CASES:
    before = picture(name + "-before")
    sides = [read(name + "-after") for read in (picture, mesh)]
    if not before or not all(sides) or before != mesh(name + "-before"):
        fails.append(f"{name}: an export is missing, or the two didn't start alike")
        continue
    for which, read in (("picture", picture), ("mesh", mesh)):
        if read(name + "-undone") != before:
            fails.append(f"{name}: undo is not exact ({which})")
    start, ours, today = places(before), places(sides[0]), places(sides[1])
    third = shifted(name + "-after")
    if not third:
        fails.append(f"{name}: an export is missing (shifted)")
        continue
    itself = places(third)
    up, up_today, up_itself = moved(ours, start), moved(today, start), moved(itself, start)
    high, high_today, high_itself = max(up), max(up_today), max(up_itself)
    if high_today == 0.0:
        fails.append(f"{name}: the stroke moved nothing")
        continue
    off = moved(ours, today)
    apart = sorted(d / high_today for d, m, n in zip(off, up, up_today) if m or n)
    own = sorted(d / high_today for d, m, n in zip(moved(itself, today), up_itself, up_today) if m or n)
    p99, own99 = line(apart, 0.99), line(own, 0.99)
    print(f"{name}: {len(apart)} points, height {high / high_today:.3f} of today's (itself {high_itself / high_today:.3f}), median {line(apart, 0.5):.3f} ({line(own, 0.5):.3f}), "
          f"p90 {line(apart, 0.9):.3f} ({line(own, 0.9):.3f}), p99 {p99:.3f} ({own99:.3f}), apart {apart[-1]:.3f} ({own[-1]:.3f})")
    for what, some in (("moved", [i for i, m in enumerate(up_today) if m]), ("off by over 0.15", [i for i, d in enumerate(off) if d > 0.15 * high_today])):
        if some:
            span = [(min(start[3 * i + k] for i in some), sum(start[3 * i + k] for i in some) / len(some), max(start[3 * i + k] for i in some)) for k in range(3)]
            print(f"    {what}: {len(some)} points, " + ", ".join(f"{'xyz'[k]} {lo:.3f} | {mid:.3f} | {hi:.3f}" for k, (lo, mid, hi) in enumerate(span)))
    # Never higher than today's. Not lower either; for Roll without its highest hundredth: where two tiles meet, a few points get both or one, by a
    # fraction of a pixel (today's brush half a pixel over is as far from itself there).
    low, low_today, low_itself = (line(sorted(m for m in u if m), 0.99) if name.startswith("roll") else max(u) for u in (up, up_today, up_itself))
    print(f"    height without the seams: {low / low_today:.3f} of today's ({low_itself / low_today:.3f})")
    if high > 1.08 * max(high_today, high_itself) or low < 0.92 * min(low_today, low_itself) or p99 > max(0.15, 1.25 * own99):
        fails.append(f"{name}: not the stroke the brush on the mesh leaves")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
