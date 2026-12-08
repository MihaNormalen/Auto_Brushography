"""
probe.py - finds where THIS brush with THIS paint touches THIS paper, on the white margin around the artwork.

    python probe.py               homes, photographs, asks, paints four long lines, measures, saves probe_result.json
    python probe.py --plan_only   only the plan picture (the machine is not touched)
    python probe.py --analyse     measure again from the saved pictures (probe_before.png / probe_after.png / probe_plan.json)

The long lines. Four lines run along the four sides of the paper, inside the white margin, each covering most of its side
(PROBE_END_MM of paper is left at both ends). Along each line the brush goes DOWN slowly and steadily, from a height that is
surely in the air (PROBE_ABOVE_MM above the expected contact) to a height that is surely deep enough (PROBE_BELOW_MM below).
The camera measures how wide the mark is at every point along the line:
  - touch point = where the mark first reaches PROBE_CONTACT_WIDTH_MM; its position along the line gives the height there;
  - paint reference = touch height minus PROBE_MARGIN_MM (deeper): the lines are painted from there, so they sit on the
    reliable part of the width curve, not on the edge where a small height error changes the width a lot;
  - the four touch heights around the sheet give the tilt of the paper (a plane through four points, with a check).
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

import brush_profile as BP
import paint as PT
import settings as S
import vision as V

BEFORE, AFTER, PLAN = "probe_before.png", "probe_after.png", "probe_plan.json"
HERE = os.path.dirname(os.path.abspath(__file__))
LAST_STATUS = ""            # why the last run_probes gave no result (paint.py writes it into the console and the G-code header)

# settings of this tool, with defaults: an older settings.py without them keeps working
PROBE_END_MM = float(getattr(S, "PROBE_END_MM", 8.0))           # paper left free at each end of a line
PROBE_SAMPLE_MM = float(getattr(S, "PROBE_SAMPLE_MM", 1.0))     # one point of the line every this many mm
PROBE_ABOVE_MM = float(getattr(S, "PROBE_ABOVE_MM", 1.0))       # the line starts this far ABOVE the expected contact (in the air)
PROBE_BELOW_MM = float(getattr(S, "PROBE_BELOW_MM", 3.0))
PROBE_COUNT = int(getattr(S, "PROBE_COUNT", 4))                   # 4 = one line per edge (touch + tilt); 2 = left + right only
PROBE_SIDES = (("left", "right", "top", "bottom") if PROBE_COUNT >= 4                      # 2: PROBE_PAIR, left + right by default:
               else tuple(getattr(S, "PROBE_PAIR", ("left", "right"))))                      # the paper lies flattest there (user, 2026-11-01)
PROBE_LINE_MM = float(getattr(S, "PROBE_LINE_MM", 80.0))          # ONE line per side, this long at most, centred on its edge: one dip covers it
PROBE_LINE_MIN_MM = float(getattr(S, "PROBE_LINE_MIN_MM", 50.0))  # ... and at least this long (shorter: that edge has no room)
PROBE_CLEAR_MM = float(getattr(S, "PROBE_CLEAR_MM", 8.0))         # a new line keeps this far from paint already along the edge
PROBE_REACH_MM = float(getattr(S, "PROBE_REACH_MM", 50.0))        # how far one dip paints after the touch, until a probe has measured it
PROBE_RETRY_MM = float(getattr(S, "PROBE_RETRY_MM", 1.0))         # when lines touch at their start, the start is raised by this much and all lines are painted again
PROBE_RETRIES = int(getattr(S, "PROBE_RETRIES", 0))               # 0 = one probe only (retries repaint the same lines on top of the old marks)               # at most this many such retries          # each side is split into pieces of at most this length; every piece gets its own dip and its own ramp       # and ends this far BELOW it
PROBE_MARGIN_MM = float(getattr(S, "PROBE_MARGIN_MM", 0.25))    # paint reference = touch height minus this (deeper)
PROBE_COLOR = getattr(S, "PROBE_COLOR", "blue")
PROBE_CONTACT_WIDTH_MM = float(getattr(S, "PROBE_CONTACT_WIDTH_MM", 0.9))
PROBE_INSET_MM = float(getattr(S, "PROBE_INSET_MM", 5.0))       # the lines are this far inside the paper's edge
PROBE_STEP_STROKES = bool(getattr(S, "PROBE_STEP_STROKES", True))  # short strokes landed like artwork lines give height + width curve
PROBE_STEP_COUNT = int(getattr(S, "PROBE_STEP_COUNT", 10))
PROBE_STEP_LEN_MM = float(getattr(S, "PROBE_STEP_LEN_MM", 5.0))
PROBE_STEP_GAP_MM = float(getattr(S, "PROBE_STEP_GAP_MM", 3.5))
PROBE_STEP_ABOVE_MM = float(getattr(S, "PROBE_STEP_ABOVE_MM", 0.75))
PROBE_STEP_BELOW_MM = float(getattr(S, "PROBE_STEP_BELOW_MM", 2.75))
PROBE_FILE = os.path.join(HERE, getattr(S, "PROBE_FILE", "probe_result.json"))   # a plain name = next to the scripts
SHEET_FILE = os.path.join(HERE, "probe_sheet.json")             # where the last sheet was and how many probes it has had
REACH_FILE = os.path.join(HERE, "probe_reach.json")             # how far the last brush painted on one dip after the touch
PROBE_OFFSET_MAX_MM = float(getattr(S, "PROBE_OFFSET_MAX_MM", 6.0))          # a measured tip offset larger than this is not used
PROBE_OFFSET_SCATTER_MM = float(getattr(S, "PROBE_OFFSET_SCATTER_MM", 0.5))  # ... nor one where the lines disagree with the fit by more
Z_MIN = float(getattr(S, "Z_MIN_MM", 0.3))  # (Z_MIN_MM)                                                      # the machine is never sent below this Z


# ------------------------------------------------------------------------------------------------ planning
def zpath(p, s):
    """The commanded Z at distance s (mm) along line p: a straight slope from z_start to z_end."""
    return p["z_start"] + (p["z_end"] - p["z_start"]) * (np.asarray(s, float) / p["length"])


def plan_probes(pf, contact_guess):
    """Four long lines inside the paper's sides (inset PROBE_INSET_MM from the edge, PROBE_END_MM short of each corner).
    Each line: start, direction, its length and Z at its two ends, and one sample point per PROBE_SAMPLE_MM."""
    o, u, v = np.array(pf["origin_mm"]), np.array(pf["u"]), np.array(pf["v"])
    inset, end, ds = PROBE_INSET_MM, PROBE_END_MM, PROBE_SAMPLE_MM
    z_start = contact_guess + PROBE_ABOVE_MM
    z_end = max(Z_MIN, contact_guess - PROBE_BELOW_MM)
    # (name, axis the line runs along, fixed coordinate, from, to), coordinates in the paper's u / v axes (mm)
    spec = [("left", "v", pf["a_left"] + inset, pf["b_bot"] + end, pf["b_top"] - end),
            ("right", "v", pf["a_right"] - inset, pf["b_bot"] + end, pf["b_top"] - end),
            ("top", "u", pf["b_top"] - inset, pf["a_left"] + end, pf["a_right"] - end),
            ("bottom", "u", pf["b_bot"] + inset, pf["a_left"] + end, pf["a_right"] - end)]
    probes = []
    for name, axis, fixed, t0, t1 in spec:
        n = max(2, int(round((t1 - t0) / ds)))
        if axis == "v":
            start, d = o + fixed * u + t0 * v, v
        else:
            start, d = o + t0 * u + fixed * v, u
        L = n * ds
        p = {"name": name, "start": start.tolist(), "dir": d.tolist(), "normal": [-float(d[1]), float(d[0])],
             "length": float(L), "seg": ds, "z_start": float(z_start), "z_end": float(z_end)}
        p["z_steps"] = [float(zpath(p, (i + 0.5) * ds)) for i in range(n)]    # Z at the middle of every sample cell
        probes.append(p)
    return probes


EDGES = {"left": (3, 0), "right": (2, 1), "top": (0, 1), "bottom": (3, 2)}   # corners tl, tr, br, bl: from -> to along each edge


def paint_reach_mm():
    """How far the brush painted on one dip after the touch, as the last probe measured it (probe_reach.json), else PROBE_REACH_MM."""
    try:
        return max(10.0, float(json.load(open(REACH_FILE))["reach_mm"]))
    except Exception:
        return PROBE_REACH_MM


def note_reach(probes, results):
    """After every probe (also one without a result): how far the paint lasted after the touch. A line that ran out gives the
    reach itself; lines that never ran out only say it is at least what they painted."""
    ran_out = [r["starved_at_mm"] - r["s_contact"] for r in results if r.get("ok") and "starved_at_mm" in r]
    lasted = [p["length"] - r["s_contact"] for p, r in zip(probes, results) if r.get("ok") and "starved_at_mm" not in r]
    if ran_out:
        reach, how = min(ran_out), "ran out"
    elif lasted:
        reach, how = max(min(lasted), paint_reach_mm()), "lasted to the end"
    else:
        return
    json.dump({"reach_mm": round(float(reach), 1), "how": how, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, open(REACH_FILE, "w"))


def ramp_length():
    """How long a probe line is: steep enough that the part BELOW the expected touch (PROBE_BELOW_MM deeper) is painted within
    80 % of what one dip lasts (paint_reach_mm): a brush that holds little paint gets a steeper ramp and still shows how wide it
    can paint (2026-11-08: 140 mm lines ran out of paint 13 mm after the touch). Within PROBE_LINE_MIN_MM .. PROBE_LINE_MM."""
    need = (PROBE_ABOVE_MM + PROBE_BELOW_MM) * 0.8 * paint_reach_mm() / max(PROBE_BELOW_MM, 0.1)
    return float(min(PROBE_LINE_MM, max(need, PROBE_LINE_MIN_MM)))


def _free_line(frame, H_inv, C, centre, ia, ib, L_want):
    """Where a probe line fits along one edge without touching paint already there (old probe lines of any sheet or day): the
    camera picture is read along the strip the line would use; what is darker than the paper there, plus PROBE_CLEAR_MM, is
    taken. Returns (start, direction, inside normal, length) for the longest free stretch, as near the edge's middle as it fits,
    at most L_want and at least PROBE_LINE_MIN_MM long - or None (no room on this edge)."""
    A, B = C[ia], C[ib]
    L_edge = float(np.linalg.norm(B - A))
    d = (B - A) / L_edge
    nrm = np.array([-d[1], d[0]])
    if np.dot(nrm, centre - A) < 0:
        nrm = -nrm
    s = np.arange(0.0, L_edge, 1.0)
    across = np.linspace(PROBE_INSET_MM - 2.5, PROBE_INSET_MM + 2.5, 6)
    pts = A[None, None, :] + s[:, None, None] * d + across[None, :, None] * nrm
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    px = np.round(V.mm_to_px_array(H_inv, pts.reshape(-1, 2))).astype(int)
    inside = (px[:, 0] >= 0) & (px[:, 0] < gray.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < gray.shape[0])
    g = np.zeros(len(px), float)
    g[inside] = gray[px[inside, 1], px[inside, 0]]
    g = g.reshape(len(s), len(across))
    paper = float(np.percentile(g[g > 0], 85)) if (g > 0).any() else 255.0
    taken = ((g < 0.75 * paper) | (g == 0)).any(axis=1)                    # paint (or outside the picture) across the strip
    k = int(round(PROBE_CLEAR_MM))
    taken = np.convolve(taken.astype(int), np.ones(2 * k + 1, int), mode="same") > 0
    ok = ~taken & (s >= PROBE_END_MM) & (s <= L_edge - PROBE_END_MM)
    best = None
    i = 0
    while i < len(s):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and ok[j + 1]:
            j += 1
        a, b = s[i], s[j]
        Lt = min(L_want, b - a)
        if Lt >= PROBE_LINE_MIN_MM:
            c = float(np.clip(0.5 * L_edge, a + 0.5 * Lt, b - 0.5 * Lt))     # as near the edge's middle as the stretch allows
            key = (round(Lt), -abs(c - 0.5 * L_edge))
            if best is None or key > best[0]:
                best = (key, c, Lt)
        i = j + 1
    if best is None:
        return None
    _, c, Lt = best
    return A + PROBE_INSET_MM * nrm + (c - 0.5 * Lt) * d, d, nrm, Lt


def plan_probes_on_sheet(corners_mm, contact_guess, slot=0, frame=None):
    """Probe lines inside each PROBE_INSET_MM from its OWN sheet edge (corners tl, tr, br, bl in machine mm). One line per side,
    ramp_length() long (steep enough for what one dip paints), with its own dip and its own ramp from PROBE_ABOVE_MM above the
    expected contact down to PROBE_BELOW_MM below it.
    frame (the camera picture before the probe): each line goes where its edge is still FREE of paint (_free_line); with
    PROBE_COUNT = 2 and no room on the PROBE_PAIR edges, the other pair is used; no room anywhere = SystemExit before anything
    moves. Without a frame: the old way, moved along the edge by `slot` (how many probes this sheet already had)."""
    C = np.array(corners_mm, float)
    centre = C.mean(axis=0)
    ds = PROBE_SAMPLE_MM
    z_start = contact_guess + PROBE_ABOVE_MM
    z_end = max(Z_MIN, contact_guess - PROBE_BELOW_MM)
    L_want = ramp_length()
    if frame is None:
        places = {n: _edge_line(C, centre, *EDGES[n], L_want, slot) for n in PROBE_SIDES}
    else:
        H_inv = V.load_calibration()["H_inv"]
        tries = [tuple(PROBE_SIDES)]
        if PROBE_COUNT < 4:
            tries.append(("top", "bottom") if set(PROBE_SIDES) == {"left", "right"} else ("left", "right"))
        places = None
        for sides in tries:
            got = {n: _free_line(frame, H_inv, C, centre, *EDGES[n], L_want) for n in sides}
            if all(v is not None for v in got.values()):
                places = got
                if sides != tuple(PROBE_SIDES):
                    print(f"probes: no free room along the {' / '.join(PROBE_SIDES)} edges (paint already there): "
                          f"the lines go along {' / '.join(sides)} instead")
                break
        if places is None:
            raise SystemExit("PROBE STOPPED before the machine moved: no free place for probe lines along the sheet's edges "
                             f"(each needs at least {PROBE_LINE_MIN_MM:g} mm without paint, {PROBE_CLEAR_MM:g} mm clear of old marks). "
                             "Use a new sheet, or run with --no_probe / --probe_file. Nothing was painted.")
    probes = []
    for name, (start, d, nrm, L_total) in places.items():
        nsamp = max(2, int(round(L_total / ds)))
        p = {"name": name, "start": np.asarray(start).tolist(), "dir": np.asarray(d).tolist(), "normal": np.asarray(nrm).tolist(),
             "length": float(nsamp * ds), "seg": ds, "z_start": float(z_start), "z_end": float(z_end)}
        p["z_steps"] = [float(zpath(p, (i + 0.5) * ds)) for i in range(nsamp)]
        probes.append(p)
    return probes


def _edge_line(C, centre, ia, ib, L_want, slot):
    """A line inside the sheet edge from corner ia to ib: PROBE_INSET_MM in, PROBE_END_MM short of the corners, at most L_want
    long, centred on the edge and moved along it by the slot. Returns (start, direction, inside normal, length)."""
    A, B = C[ia], C[ib]
    e = B - A
    L_edge = float(np.linalg.norm(e))
    d = e / L_edge
    nrm = np.array([-d[1], d[0]])
    if np.dot(nrm, centre - A) < 0:
        nrm = -nrm
    start0 = A + PROBE_INSET_MM * nrm + PROBE_END_MM * d
    L_full = L_edge - 2.0 * PROBE_END_MM
    L_total = min(L_full, L_want)
    start0 = start0 + 0.5 * (L_full - L_total) * d                      # centred on the edge
    room = 0.5 * (L_full - L_total)                                     # how far the line can move either way along its edge
    step = min(L_total + 10.0, room)                                    # one line length (+10 mm) aside: clear of the old line
    shifts = (0.0, step, -step, 0.5 * step, -0.5 * step)
    return start0 + shifts[slot % len(shifts)] * d, d, nrm, L_total


def plan_step_row(corners_mm, contact_guess, slot=0, frame=None):
    """PROBE_STEP_STROKES: a row of strokes each painted like an artwork stroke (glide in, HOLD a constant depth, glide out) at
    depths from PROBE_STEP_ABOVE_MM above the expected contact down to PROBE_STEP_BELOW_MM below it. Their widths give the width
    curve AS STROKES ARE PAINTED: a stroke that holds its depth spreads wider than the sloping ramp passing through it (artwork
    0.4-1.4 mm wider than the ramp's curve, 2026-11-09). The row goes along an edge the ramp lines do not use, where the camera
    (frame) sees it free of paint; without a frame along the top edge. None when off or no edge has room."""
    if not PROBE_STEP_STROKES:
        return None
    C = np.array(corners_mm, float)
    n, sl, gap = PROBE_STEP_COUNT, PROBE_STEP_LEN_MM, PROBE_STEP_GAP_MM
    want = n * sl + (n - 1) * gap
    place = None
    if frame is not None:
        H_inv = V.load_calibration()["H_inv"]
        for name in [e for e in ("left", "right", "top", "bottom") if e not in PROBE_SIDES]:
            place = _free_line(frame, H_inv, C, C.mean(axis=0), *EDGES[name], want)
            if place is not None:
                break
        if place is None:
            print("probe step strokes: no free edge for them (the ramp lines use the others): the curve comes from the ramp lines")
            return None
    else:
        place = _edge_line(C, C.mean(axis=0), 0, 1, want, slot)
    start, d, nrm, L = place
    n = max(3, int((L + gap) // (sl + gap)))                             # a short edge takes fewer strokes
    zs = np.linspace(contact_guess + PROBE_STEP_ABOVE_MM, max(Z_MIN, contact_guess - PROBE_STEP_BELOW_MM), n)
    strokes = [{"s0": k * (sl + gap), "s1": k * (sl + gap) + sl, "z": float(z)} for k, z in enumerate(zs)]
    return {"name": "steps", "start": start.tolist(), "dir": d.tolist(), "normal": nrm.tolist(),
            "length": float(strokes[-1]["s1"]), "strokes": strokes}


def paper_check_text(probes, corners_mm):
    """One line for the console: how far each probe line sits inside its own sheet edge (start and end)."""
    C = np.array(corners_mm, float)
    area = 0.5 * sum(C[i, 0] * C[(i + 1) % 4, 1] - C[(i + 1) % 4, 0] * C[i, 1] for i in range(4))
    sign = 1.0 if area > 0 else -1.0
    own_edge = {"top": 0, "right": 1, "bottom": 2, "left": 3}
    parts = []
    for p in probes:
        i = own_edge[p["name"].split()[0]]
        a, b = C[i], C[(i + 1) % 4]
        e = b - a
        n = max(np.linalg.norm(e), 1e-9)
        s_ = np.array(p["start"], float)
        end = s_ + np.array(p["dir"], float) * float(p["length"])
        m = [sign * (e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])) / n for q in (s_, end)]
        parts.append(f"{p['name']} {min(m):.1f}-{max(m):.1f} mm")
    w = float(np.linalg.norm(C[1] - C[0])); h = float(np.linalg.norm(C[2] - C[1]))
    return f"paper check: sheet {w:.0f} x {h:.0f} mm; probe lines inside their own edges: " + ", ".join(parts)


def build_gcode(probes, dish, cfg, contact_guess, steps=None):
    """The painter's own dip, then for every line: the brush goes to its start in the air and descends steadily along it.
    steps (plan_step_row): after one more dip, each short stroke is landed and lifted exactly like an artwork line
    (Painter._land / _lift), with its glide height taken from the expected contact as the painting takes it from the probe's."""
    P = PT.Painter(cfg)
    ds = PROBE_SAMPLE_MM
    for k, p in enumerate(probes, 1):
        sx, sy = p["start"]
        d = np.array(p["dir"])
        n = len(p["z_steps"])
        P.gcode.append(f"; ===== PROBE LINE {k} {p['name']}: {p['length']:.0f} mm, Z {p['z_start']:.2f} -> {p['z_end']:.2f} =====")
        P._dip_and_travel(sx, sy, dish)
        P._pen_down(p["z_start"])                                       # the start is in the air
        for i in range(1, n + 1):
            s = i * ds
            P.gcode.append(f"G1 X{sx + s * d[0]:.3f} Y{sy + s * d[1]:.3f} Z{float(zpath(p, s)):.3f}")
        P.gcode.append(f"G0 Z{cfg['z_low']:.3f} F3000")
    if steps:
        o, d = np.array(steps["start"]), np.array(steps["dir"])
        P.cfg = dict(P.cfg, z_paint=float(contact_guess), tilt=None)    # the glide's air height, as for the artwork
        P.gcode.append(f"; ===== PROBE STEP STROKES: {len(steps['strokes'])} strokes, Z {steps['strokes'][0]['z']:.2f} -> "
                       f"{steps['strokes'][-1]['z']:.2f}, landed like artwork lines =====")
        # a fresh dip whenever about 60 % of what this brush paints on one dip (paint_reach_mm) is used: a whole row on one dip
        # painted its deep end dry (a brush that runs dry after 30 mm)
        per_dip = max(1, int(0.6 * paint_reach_mm() // max(PROBE_STEP_LEN_MM, 1.0)))
        for i, st in enumerate(steps["strokes"]):
            a, b = o + st["s0"] * d, o + st["s1"] * d
            if i % per_dip == 0:
                P._dip_and_travel(*P._lead_point(a, -d), dish)
            P._set_speed("travel")
            P._land(a, (-d[0], -d[1]), st["z"])
            P.gcode.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} Z{st['z']:.3f}")
            P._lift(b, (d[0], d[1]))
    P.gcode.append(f"G0 Z{cfg['z_high']:.3f} F3000")
    return "\n".join(P.gcode)


# ------------------------------------------------------------------------------------------------ measuring
def ink_difference(frame1, frame2, paper_poly_px):
    """What became darker between the two pictures (inside the paper only), in grey levels."""
    g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    poly = np.zeros(g1.shape, np.uint8)
    cv2.fillPoly(poly, [np.round(np.array(paper_poly_px)).astype(np.int32)], 255)
    inside = cv2.erode(poly, np.ones((5, 5), np.uint8)) > 0
    g2 = g2 * (float(np.median(g1[inside])) / max(float(np.median(g2[inside])), 1.0))        # the same exposure
    d = np.clip(cv2.GaussianBlur(g1 - g2, (0, 0), 0.7), 0, None)
    d[~inside] = 0
    return d


def _profiles(D, H_inv, p, s_vals, t_vals):
    S_, T_ = np.meshgrid(s_vals, t_vals, indexing="ij")
    pts = np.array(p["start"])[None, None, :] + S_[..., None] * np.array(p["dir"]) + T_[..., None] * np.array(p["normal"])
    px = V.mm_to_px_array(H_inv, pts.reshape(-1, 2)).reshape(S_.shape + (2,))
    return map_coordinates(D, [px[..., 1], px[..., 0]], order=1, mode="nearest")


def _runs_width(row, thr, dt):
    """Width (mm) of the contiguous run above thr that contains the maximum, with linear interpolation at its two ends."""
    i = int(np.argmax(row))
    if row[i] < thr:
        return 0.0, 0.0
    a = i
    while a > 0 and row[a - 1] >= thr:
        a -= 1
    b = i
    while b < len(row) - 1 and row[b + 1] >= thr:
        b += 1
    left = a - ((row[a] - thr) / max(row[a] - row[a - 1], 1e-6) if a > 0 else 0.0)
    right = b + ((row[b] - thr) / max(row[b] - row[b + 1], 1e-6) if b < len(row) - 1 else 0.0)
    cen = float(np.sum(np.arange(a, b + 1) * row[a:b + 1]) / max(row[a:b + 1].sum(), 1e-6))
    return (right - left) * dt, cen


def measure_line(D, H_inv, p, w_ref=PROBE_CONTACT_WIDTH_MM):
    """The width of the mark at every sample of one line, then the touch point: where the widths first reach w_ref."""
    seg, zs, L = p["seg"], p["z_steps"], p["length"]
    n = len(zs)
    out = {"name": p["name"], "ok": False, "flags": [], "zs": list(zs)}
    ds, dt = 0.25, 0.2
    s_vals = np.arange(-2.0, L + 2.0 + 1e-9, ds)
    # across the line +-8 mm: near the sheet edges, outside the calibrated area, the paint was seen 3.5 mm beside the planned line
    # (2026-10-28, big sheet) and fell into the background band of the old +-5 mm window
    t_vals = np.arange(-8.0, 8.0 + 1e-9, dt)
    I = _profiles(D, H_inv, p, s_vals, t_vals)
    edge = np.abs(t_vals) > 6.8
    I = I - np.median(I[:, edge], axis=1, keepdims=True)
    peak = I.max(axis=1)
    noise = 1.4826 * float(np.median(np.abs(I[:, edge]))) + 1e-3
    full = float(np.percentile(peak, 92)) if peak.max() > 0 else 0.0
    if full < max(15.0, 8 * noise):
        out["flags"].append("no paint seen on this line: no paint on the brush, or the brush never reached the paper")
        return out
    vis = max(6.0, 5 * noise)
    widths = np.zeros(n)
    for i in range(n):
        lo, hi = (i + 0.25) * seg, (i + 0.75) * seg                     # the middle of the sample cell, away from its ends
        ws = []
        for j in np.nonzero((s_vals >= lo) & (s_vals <= hi))[0]:
            if peak[j] >= vis:
                wdt, _ = _runs_width(I[j], 0.5 * peak[j], dt)
                ws.append(wdt)
        if ws:
            widths[i] = float(np.median(ws))
    widths[widths < 0.5] = 0.0
    # drops from the freshly dipped brush or splashes from the dish beside the sheet can mark the line before the real touch, even
    # at its very start (2026-10-29 left line at 9.21; 2026-10-30 left line: specks at 0-3, 10 and 20 mm, the mark from 39 mm):
    # the real mark keeps going for at least 5 mm, everything before the first such run is ignored
    marked = np.r_[widths > 0, False]
    run_min = max(2, int(round(5.0 / seg)))
    k_run, i = None, 0
    while i < n:
        if marked[i]:
            j = i
            while marked[j]:
                j += 1
            if j - i >= run_min:
                k_run = i
                break
            i = j
        i += 1
    if k_run is not None and (widths[:k_run] > 0).any():
        widths[:k_run] = 0.0
        out["flags"].append(f"specks before {(k_run + 0.5) * seg:.0f} mm (not a continuing mark): ignored")
    # the brush runs out of paint towards the deep end: the mark gets clearly narrower again and STAYS so for 5 mm (smoothed
    # widths). Two narrow samples in a row were not enough: a full brush whose belly has just gone down paints a streaky mark
    # (4.3 1.6 4.4 2.4 4.7, 2026-11-09 ko/79) and that cut the curve off at 1.25 mm as 'ran out of paint 5 mm after the touch'
    from scipy.ndimage import median_filter
    wf = median_filter(widths, size=5, mode="nearest")
    runmax = np.maximum.accumulate(wf)
    stop = n
    hold = max(3, int(round(5.0 / seg)))
    for i in range(1, n - hold):
        if runmax[i] >= w_ref and (runmax[i] - wf[i:i + hold] >= 0.5).all():
            stop = i
            out["starved_at_mm"] = float((i + 0.5) * seg)
            break
    env = np.maximum.accumulate(widths)
    over = np.nonzero(env >= w_ref)[0]
    out.update({"widths": widths.tolist(), "stop": int(stop)})
    if len(over) == 0:
        out["flags"].append(f"never reached {w_ref:g} mm: the lowest height ({zs[-1]:.2f}) is not deep enough, or the paint ran out")
        out["contact_below_range"] = True
        return out
    k = int(over[0])
    if k == 0:
        out["flags"].append(f"already marks at the start ({zs[0]:.2f}): the contact is ABOVE the start of the line (raise PROBE_ABOVE_MM)")
        out["contact_above_range"] = True
        return out
    w0, w1 = env[k - 1], env[k]
    f = (w_ref - w0) / max(w1 - w0, 1e-6)
    out.update({"ok": True,
                "z_contact": float(zs[k - 1] + f * (zs[k] - zs[k - 1])),
                "s_contact": float((k - 0.5 + f) * seg)})                # distance along the line from its start
    out["z_first"], out["s_first"] = out["z_contact"], out["s_contact"]  # the first continuous mark (same_touch_rule)
    # a hanging drop or the tip hairs can draw a flat ~1 mm trail long before the brush presses on the paper (2026-11-01: the top
    # line marked from Z 6.25 while it only started to widen at 4.60, the right line had no trail and widened at once at 4.37):
    # the touch is where the mark starts to WIDEN - a fit of "flat trail, then growing" over the mark up to 2.5 mm wide
    zt = _widening_start(np.asarray(zs, float), widths, k, stop)
    if zt is not None and zt < out["z_contact"] - 0.05:
        s_of = np.interp(zt, np.asarray(zs, float)[::-1], ((np.arange(n) + 0.5) * seg)[::-1])
        out["flags"].append(f"flat trail from {out['z_contact']:.2f} (drop or tip hairs, not pressing): touch where it widens, {zt:.2f}")
        out.update({"z_contact": float(zt), "s_contact": float(s_of)})
    return out


def _widening_start(zs, widths, k, stop, w_top=2.5):
    """Z where the mark starts to grow: least-squares fit of w = w0 + slope * max(0, z_t - z) over the samples from the first mark
    (k) until the mark is w_top wide; None when there is too little of it or it never grows."""
    i1 = min(stop, len(widths))
    env = np.maximum.accumulate(widths[k:i1])
    over = np.nonzero(env >= w_top)[0]
    i1 = k + (int(over[0]) + 1 if len(over) else len(env))
    z, w = zs[k:i1], widths[k:i1]
    sel = w > 0
    z, w = z[sel], w[sel]
    if len(z) < 6:
        return None
    best = None
    for zt in np.arange(z.min() + 0.3, z.max() + 1e-9, 0.01):
        x = np.maximum(0.0, zt - z)
        A = np.stack([np.ones_like(x), x], 1)
        coef, *_ = np.linalg.lstsq(A, w, rcond=None)
        sse = float(((A @ coef - w) ** 2).sum())
        if coef[1] > 0.1 and (best is None or sse < best[0]):
            best = (sse, float(zt))
    return best[1] if best else None


def measure_steps(D, H_inv, steps):
    """Width of every stroke over its SECOND half (it has held its depth there and spread as an artwork stroke does), up to 1 mm
    before its end, measured across it like the sloping lines. 0 = no mark (the stroke stayed in the air)."""
    dt = 0.2
    t_vals = np.arange(-8.0, 8.0 + 1e-9, dt)
    edge = np.abs(t_vals) > 6.8
    o, d = np.array(steps["start"]), np.array(steps["dir"])
    out = []
    for st in steps["strokes"]:
        mid = 0.5 * (st["s0"] + st["s1"])
        s_vals = np.arange(mid, max(mid + 0.5, st["s1"] - 1.0) + 1e-9, 0.25)
        I = _profiles(D, H_inv, steps, s_vals, t_vals)
        I = I - np.median(I[:, edge], axis=1, keepdims=True)
        noise = 1.4826 * float(np.median(np.abs(I[:, edge]))) + 1e-3
        peak = I.max(axis=1)
        ws = [_runs_width(I[j], 0.5 * peak[j], dt)[0] for j in range(len(s_vals)) if peak[j] >= max(10.0, 6 * noise)]
        w = float(np.median(ws)) if len(ws) >= 0.5 * len(s_vals) else 0.0
        xy = o + mid * d
        out.append({"x": float(xy[0]), "y": float(xy[1]), "z": float(st["z"]), "w": w if w >= 0.5 else 0.0})
    return out


def probes_needed():
    """How many good lines a result needs: 4 for the tilt plane (with a check), or both lines with PROBE_COUNT = 2."""
    return 4 if PROBE_COUNT >= 4 else len(PROBE_SIDES)


def bend_shape(bend, x, y):
    """The bend's shape (paint.py has it, the painting uses the same): +1 at the top / bottom touches, -1 at the left / right ones."""
    return PT.paper_bend_shape(bend, x, y)


def solve(results, probes, pf, w_ref=PROBE_CONTACT_WIDTH_MM, margin=PROBE_MARGIN_MM, steps=None):
    """Tilt of the paper from the touch points of all lines (a plane), then the width curve from every sample.
    steps (measure_steps): when the short strokes painted, THEY set the touch height (the plane is moved to where a landed stroke
    starts to mark) and the width curve; the sloping lines then only give the tilt."""
    good = [(r, p) for r, p in zip(results, probes) if r["ok"]]
    if len(good) < probes_needed():                                      # a plane has 3 numbers: with fewer there is no check
        return None
    o = np.array(pf["origin_mm"])
    xc, yc = float(o[0]), float(o[1])
    pos = np.array([np.array(p["start"]) + r["s_contact"] * np.array(p["dir"]) for r, p in good])
    z = np.array([r["z_contact"] for r, _ in good])
    use = np.ones(len(z), bool)
    if PROBE_COUNT >= 4:
        A = np.stack([np.ones(len(z)), pos[:, 0] - xc, pos[:, 1] - yc], axis=1)
        for _ in range(3):
            sol, *_ = np.linalg.lstsq(A[use], z[use], rcond=None)
            res = z - A @ sol
            mad = 1.4826 * np.median(np.abs(res[use])) + 1e-3
            new = np.abs(res) < max(3 * mad, 0.12)
            if new.sum() < 3 or (new == use).all():
                break
            use = new
        b, c = float(sol[1]), float(sol[2])
    else:                                                                # PROBE_COUNT = 2 (left + right): a straight slope from one to the other
        d = pos[1] - pos[0]                                              # (along the lines' own direction the paper counts as level)
        L2 = float(d @ d)
        g = (z[1] - z[0]) / L2 if L2 > 1.0 else 0.0
        b, c = float(g * d[0]), float(g * d[1])
        res = np.zeros(len(z))
    # the contact = the MEDIAN of the lines that passed, corrected for the tilt to the centre of the paper (not the fitted intercept)
    a = float(np.median(z[use] - b * (pos[use, 0] - xc) - c * (pos[use, 1] - yc)))
    rms = float(np.sqrt((res[use] ** 2).mean()))
    # BENT paper (2026-11-11, ko/85: top / bottom touched ~1 mm higher than left / right, the plane was 0.5 mm off at EVERY line:
    # thin marks in the air near two edges, pressed too deep near the other two). With all four lines good, a bend term is added
    # that is +1 at the top / bottom touches, -1 at the left / right ones and 0 at the corners; the four touches are then matched
    # exactly. The middle of the sheet stays at the average (nothing measures it). PROBE_BEND = False = the flat plane only
    bend = None
    names = [p["name"] for _, p in good]
    if (PROBE_COUNT >= 4 and bool(getattr(S, "PROBE_BEND", True)) and use.all()
            and {"left", "right", "top", "bottom"} <= set(names)):
        P_ = {n: pos[names.index(n)] for n in ("left", "right", "top", "bottom")}
        m1, m2 = 0.5 * (P_["top"] + P_["bottom"]), 0.5 * (P_["left"] + P_["right"])
        e1, e2 = P_["bottom"] - P_["top"], P_["right"] - P_["left"]
        h1, h2 = 0.5 * float(np.linalg.norm(e1)), 0.5 * float(np.linalg.norm(e2))
        if h1 > 20.0 and h2 > 20.0:
            bend = {"m1": [float(v) for v in m1], "e1": [float(v) for v in e1 / (2 * h1)], "h1": h1,
                    "m2": [float(v) for v in m2], "e2": [float(v) for v in e2 / (2 * h2)], "h2": h2, "q": 0.0}
            s_ = np.array([bend_shape(bend, q_[0], q_[1]) for q_ in pos])
            A4 = np.stack([np.ones(len(z)), pos[:, 0] - xc, pos[:, 1] - yc, s_], axis=1)
            sol4, *_ = np.linalg.lstsq(A4, z, rcond=None)
            a, b, c, bend["q"] = (float(v) for v in sol4)
            if abs(bend["q"]) < 0.05:
                bend = None                                              # flat enough: the plane alone
                a = float(np.median(z - b * (pos[:, 0] - xc) - c * (pos[:, 1] - yc)))
            else:
                print(f"probes: the paper is BENT: {abs(bend['q']):.2f} mm {'up' if bend['q'] > 0 else 'down'} at the top / bottom lines "
                      f"and {'down' if bend['q'] > 0 else 'up'} at the left / right ones against a flat plane (was {rms:.2f} mm RMS off): "
                      f"every stroke's Z follows the bend")
                rms = float(np.sqrt(((z - A4 @ sol4) ** 2).mean()))
    plane = lambda x, y: a + b * (x - xc) + c * (y - yc) + (bend["q"] * bend_shape(bend, x, y) if bend else 0.0)
    # the width curve against depth below the TOUCH plane, from every sample above the stop
    dep, wid = [], []
    for r, p in good:
        for i in range(r["stop"]):
            xy = np.array(p["start"]) + (i + 0.5) * p["seg"] * np.array(p["dir"])
            depth = plane(xy[0], xy[1]) - r["zs"][i]
            if depth >= -0.05 and r["widths"][i] > 0:
                dep.append(depth)
                wid.append(r["widths"][i])
    dep, wid = np.array(dep), np.array(wid)
    d_list, w_list = [0.0], [float(w_ref)]
    binned = []
    for cdep in np.arange(0.25, (dep.max() if len(dep) else 0.0) + 1e-9, 0.25):
        sel = np.abs(dep - cdep) <= 0.125
        if sel.any():
            binned.append((float(cdep), float(np.median(wid[sel]))))
    if binned and len(dep) >= 5:
        env_w = np.maximum.accumulate([w for _, w in binned])            # deeper is never narrower
        for (dd, _), ww in zip(binned, env_w):
            if ww >= w_ref * 0.98 and ww > w_list[-1] + 1e-3:
                d_list.append(dd)
                w_list.append(float(ww))
    curve_from, step_rows = "the sloping lines", None
    if steps:
        sd = np.array([plane(s_["x"], s_["y"]) - s_["z"] for s_ in steps])   # depth of each stroke below the sloping lines' touch
        sw = np.array([s_["w"] for s_ in steps])
        painted = np.nonzero(sw >= w_ref)[0]
        if len(painted) >= 3:
            k0 = int(painted[0])
            # the touch AS A LANDED STROKE SEES IT: between the last stroke without a mark and the first one with it
            d_touch = 0.5 * (sd[k0 - 1] + sd[k0]) if k0 > 0 else sd[0] - 0.2
            sd_l, sw_l = [0.0], [float(w_ref)]
            for dd, ww in zip(sd[k0:] - d_touch, np.maximum.accumulate(sw[k0:])):
                if dd > sd_l[-1] + 1e-3 and ww > sw_l[-1] + 1e-3:
                    sd_l.append(float(dd))
                    sw_l.append(float(ww))
            if len(sd_l) >= 3:
                a -= d_touch                                             # the whole plane moves (plane() reads a when called)
                d_list, w_list, curve_from = sd_l, sw_l, "the short strokes"
                step_rows = [{"depth": round(float(dd - d_touch), 2), "width": round(float(ww), 2), "z": s_["z"]}
                             for dd, ww, s_ in zip(sd, sw, steps)]
                if k0 == 0:
                    print("NOTE: the first short stroke already marked - the touch may be higher still (raise PROBE_STEP_ABOVE_MM)")
        if curve_from != "the short strokes":
            print(f"NOTE: the short strokes did not give a curve ({len(painted)} of {len(sw)} marked): curve from the sloping lines")
    if len(d_list) < 3:
        return None
    # move the curve to the PAINT REFERENCE (touch minus the margin): the thinnest line is then the width at that depth
    w_m = float(np.interp(margin, d_list, w_list))
    nd, nw = [0.0], [w_m]
    for dd, ww in zip(d_list, w_list):
        if dd > margin + 1e-9:
            nd.append(dd - margin)
            nw.append(ww)
    if len(nd) < 3:
        return None
    # direction-dependent width: the probe lines measure the mark ACROSS the line. left/right lines (along v) give the brush's
    # footprint along u, top/bottom lines (along u) the footprint along v. Relative to the average width, so 1.0 = round brush.
    def width_at(names, d_ref=0.5):
        ws = []
        for r, p in good:
            if p["name"] not in names:
                continue
            for i in range(r["stop"]):
                xy = np.array(p["start"]) + (i + 0.5) * p["seg"] * np.array(p["dir"])
                depth = plane(xy[0], xy[1]) - r["zs"][i]
                if abs(depth - d_ref) <= 0.25 and r["widths"][i] > 0:
                    ws.append(r["widths"][i])
        return float(np.median(ws)) if len(ws) >= 3 else None
    w_avg = float(np.interp(0.5, d_list, w_list))
    ext_u, ext_v = width_at({"left", "right"}), width_at({"top", "bottom"})
    aniso = None
    if ext_u and ext_v and w_avg > 0:
        aniso = [round(float(np.clip(ext_u / w_avg, 0.6, 1.6)), 3), round(float(np.clip(ext_v / w_avg, 0.6, 1.6)), 3)]
    return {"contact_center": a - margin, "touch_center": a, "margin_mm": margin, "aniso": aniso,
            "tilt_x": b, "tilt_y": c, "center_mm": [xc, yc], "rms_mm": rms, "bend": bend,
            "n_probes": len(good), "n_used": int(use.sum()), "curve": [nd, nw],
            "brush": round(w_m, 1), "w_max": float(nw[-1]), "max_depth": float(nd[-1]),
            "plane_spread_mm": float(np.ptp([plane(q[0], q[1]) for q in pos])),
            "curve_from": curve_from, "step_strokes": step_rows}


# ------------------------------------------------------------------------------------------------ pictures, reports, files
def plan_picture(frame, probes, dish, cal, path, det=None, steps=None):
    """The camera picture: the sheet's edges in GREEN, the planned probe lines in RED (numbered), the paint dish as a blue circle.
    Errors are printed, not hidden, and the full path of the file is printed when it is written."""
    import os, time
    base, ext = os.path.splitext(path)
    path = f"{base}_{time.strftime('%H%M%S')}{ext}"              # a new name: a picture that is open in a viewer cannot be overwritten
    try:
        out = frame.copy()
        if det is not None and det.get("corners_px"):
            q = np.round(np.array(det["corners_px"])).astype(np.int32)
            cv2.polylines(out, [q], True, (0, 255, 0), 3, cv2.LINE_AA)
        for k, p in enumerate(probes, 1):
            s = np.array(p["start"])
            e = s + p["length"] * np.array(p["dir"])
            pa, pb = V.mm_to_px_array(cal["H_inv"], [tuple(s), tuple(e)])
            cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 0, 255), 3, cv2.LINE_AA)
            cv2.putText(out, f"{k} {p['name']}", (int(pa[0]), int(pa[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        if steps:                                                       # the short strokes in MAGENTA
            o, d = np.array(steps["start"]), np.array(steps["dir"])
            for st in steps["strokes"]:
                pa, pb = V.mm_to_px_array(cal["H_inv"], [tuple(o + st["s0"] * d), tuple(o + st["s1"] * d)])
                cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 0, 255), 3, cv2.LINE_AA)
            pa = V.mm_to_px_array(cal["H_inv"], [tuple(o)])[0]
            cv2.putText(out, "short strokes", (int(pa[0]), int(pa[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA)
        c = V.mm_to_px_array(cal["H_inv"], [(dish[0], dish[1])])[0]
        side = getattr(S, "DISH_SQUARE_MM", None)                              # (2026-12-08) square cups (the mini)
        if side:
            q = V.mm_to_px_array(cal["H_inv"], [(dish[0] + ax * side / 2, dish[1] + ay * side / 2)
                                                for ax, ay in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).astype(np.int32)
            cv2.polylines(out, [q], True, (255, 128, 0), 3, cv2.LINE_AA)
        else:
            cv2.circle(out, (int(c[0]), int(c[1])), max(6, int(dish[2] * 2.9)), (255, 128, 0), 3, cv2.LINE_AA)
        cv2.putText(out, "paint dish", (int(c[0]) + 10, int(c[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2, cv2.LINE_AA)
        ok = cv2.imwrite(path, out)
        if not ok:
            raise OSError("cv2.imwrite returned False")
        print(f"plan picture written: {os.path.abspath(path)}  (green = sheet edges, red = probe lines)")
        return path
    except Exception as e:
        print(f"PLAN PICTURE FAILED ({type(e).__name__}: {e}) - the lines are still in probe_plan.json")
        return None


def report_picture(frame, probes, results, cal, path, sol=None, steps=None):
    out = frame.copy()
    rows = (sol or {}).get("step_strokes") or []
    if steps:                                                           # the short strokes: their Z, and the width measured (green)
        o, d = np.array(steps["start"]), np.array(steps["dir"])
        for k, st in enumerate(steps["strokes"]):
            pa, pb = V.mm_to_px_array(cal["H_inv"], [tuple(o + st["s0"] * d), tuple(o + st["s1"] * d)])
            cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 200, 255), 1, cv2.LINE_AA)
            label = f"{st['z']:.2f}" + (f"/{rows[k]['width']:.1f}" if k < len(rows) else "")
            cv2.putText(out, label, (int(pa[0]), int(pa[1]) - 8 - 12 * (k % 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 160, 0), 1, cv2.LINE_AA)
    for p, r in zip(probes, results):
        a = np.array(p["start"])
        b = a + p["length"] * np.array(p["dir"])
        pa, pb = V.mm_to_px_array(cal["H_inv"], [tuple(a), tuple(b)])
        cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 200, 255), 1, cv2.LINE_AA)
        if r["ok"]:
            xy = a + r["s_contact"] * np.array(p["dir"])
            q = V.mm_to_px_array(cal["H_inv"], [tuple(xy)])[0]
            cv2.drawMarker(out, (int(q[0]), int(q[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
            cv2.putText(out, f"{r['z_contact']:.2f}", (int(q[0]) + 6, int(q[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "?", (int(pa[0]), int(pa[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(path, out)


def print_report(probes, results, sol, contact_guess):
    print(f"\n{'line':9s} {'length':>7s} {'start Z':>8s} {'touch Z':>8s} {'touch at':>10s}   notes")
    for p, r in zip(probes, results):
        if r["ok"]:
            note = f"; the brush ran out of paint at {r['starved_at_mm']:.0f} mm" if "starved_at_mm" in r else ""
            print(f"{r['name']:9s} {p['length']:6.0f}mm {p['z_start']:8.2f} {r['z_contact']:8.2f} {r['s_contact']:6.1f} mm in{note}")
        else:
            print(f"{r['name']:9s} {p['length']:6.0f}mm {p['z_start']:8.2f} {'-':>8s}   " + "; ".join(r["flags"]))
    if sol is None and sum(1 for r in results if r["ok"]) >= probes_needed():
        starved = [r["starved_at_mm"] - r["s_contact"] for r in results if r["ok"] and "starved_at_mm" in r]
        if starved:                                                  # the paint ran out soon after the touch: the ramp sank too slowly
            print(f"\nthe touch was found on every line, but not how the width grows with depth: the brush ran out of paint "
                  f"{min(starved):.0f} mm after the touch, before it was much deeper. A steeper ramp gets deeper on one dip: a shorter "
                  f"PROBE_LINE_MM (now {PROBE_LINE_MM:g}) or a smaller PROBE_ABOVE_MM (now {PROBE_ABOVE_MM:g}) in settings.py.")
        else:
            print("\nthe touch was found on every line, but not how the width grows with depth: below the touch the lines were too short "
                  "(the ramp ends at Z_MIN_MM). Mount the brush lower, so it touches higher up.")
        return                                                       # no result to print (2026-11-08: went on and crashed)
    elif sol is None:
        print(f"\nnot enough good lines (at least {probes_needed()}) to say where the brush touches.")
        return
    print(f"\ntouch height at the middle of the paper: machine Z {sol['touch_center']:.2f}  (your setting / profile says {contact_guess:.2f}: "
          f"{sol['touch_center'] - contact_guess:+.2f} mm)")
    print(f"paint reference (touch minus {sol['margin_mm']:.2f} mm, deeper): machine Z {sol['contact_center']:.2f}  <- the paint is made from here")
    print(f"tilt of the paper: {sol['plane_spread_mm']:.2f} mm between the lines' places  "
          f"({sol['tilt_x'] * 100:+.2f} / {sol['tilt_y'] * 100:+.2f} mm per 100 mm in X / Y)")
    print(f"lines agree to {sol['rms_mm']:.2f} mm (RMS), {sol['n_used']} of {sol['n_probes']} used")
    print(f"touch height and width curve from {sol.get('curve_from', 'the sloping lines')}")
    d, w = sol["curve"]
    pick = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
    print("width of the line against depth below the paint reference:  " +
          "  ".join(f"{x:.1f}mm:{np.interp(x, d, w):.2f}" for x in pick if x <= d[-1] + 1e-9))
    print(f"thinnest line {sol['brush']:.1f} mm; the widest reached {sol['w_max']:.2f} mm at {sol['max_depth']:.1f} mm deeper")


def save_result(sol, probes, results, det, path=PROBE_FILE):
    d = dict(sol)
    d["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    d["created_ts"] = time.time()
    d["paper_corners_mm"] = det["corners_mm"] if det else None
    d["lines"] = [{"name": r["name"], "ok": r["ok"], "z_contact": r.get("z_contact"),
                   "touch_at_mm": r.get("s_contact"), "start": [float(v) for v in p["start"]], "dir": [float(v) for v in p["dir"]], "length": float(p["length"])}
                  for p, r in zip(probes, results)]
    json.dump(d, open(path, "w"), indent=1)
    return d


def load_result(path=PROBE_FILE):
    if not os.path.isfile(path):
        raise SystemExit(f"no probe result at {path}: run  python probe.py  first")
    return json.load(open(path))


def result_problems(res, det, max_age_h=6.0, max_move_mm=3.0):
    """Why a saved result (or sheet record) does not belong to this sheet: [] = it does."""
    problems = []
    age = (time.time() - res.get("created_ts", 0)) / 3600.0
    if age > max_age_h:
        problems.append(f"the probe result is {age:.0f} hours old (limit {max_age_h:.0f})")
    old = res.get("paper_corners_mm")
    if not old or not det:
        problems.append("the result does not say where its paper was")
    else:
        move = max(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(old, det["corners_mm"]))
        if move > max_move_mm:
            problems.append(f"the paper is {move:.0f} mm from where the probes were measured (limit {max_move_mm:.0f} mm)")
    w0 = touch_width_problem(res)
    if w0:
        # a doubt about the measurement, not about the sheet: a fresh probe only WARNS about it, so a reused one does too
        # (it refused the probe of pass 1 for pass 2 of the same sheet, 2026-11-13)
        print(f"   probe result: {w0} (a warning, as when it was measured)")
    return problems


def touch_width_problem(res):
    """'' or why the measured touch height is not believable: a brush that already makes a wide mark 'at the touch' was
    pressed in there, so the paper is really higher (2026-10-29: 1.76 mm at the touch, the starts left dots)."""
    import settings as _S
    curve = res.get("curve")
    lim = float(getattr(_S, "PROBE_TOUCH_W_MAX", 1.5))
    if not curve or lim <= 0:
        return ""
    w0 = float(curve[1][0])
    if w0 > lim:
        return (f"the brush already made {w0:.2f} mm 'at the touch' (limit PROBE_TOUCH_W_MAX {lim:.2f}): "
                f"the touch height is too low, the paper is really higher")
    return ""


def marks_visible(frame, res):
    """True when the result's own probe lines can be seen on the paper in this photo (it is the same sheet, not a fresh one put
    in the same place). None = the result does not say where its lines were (older results)."""
    lines = [ln for ln in res.get("lines", []) if ln.get("start") and ln.get("ok")]
    if frame is None or not lines:
        return None
    cal = V.load_calibration()
    # the DARKEST channel, not grey: a transparent colour (cyan probe lines) is barely darker in grey but clearly darker in its
    # own absorbing channel (cyan in red, magenta in green). With grey and 0.6 the 22:00 probes on a colour chart were 'not
    # there', and pass 2 painted new ones over them (2026-11-12)
    gray = frame.min(axis=2)
    h, w = gray.shape
    seen = 0
    for ln in lines:
        a, d = np.array(ln["start"], float), np.array(ln["dir"], float)
        n = np.array([-d[1], d[0]])
        s0 = float(ln.get("touch_at_mm") or 0.0)                   # the paint starts at the touch point
        dark, vals = 0, []
        ss = np.linspace(s0, ln["length"], 30)
        for s in ss:
            pts = [tuple(a + s * d + t * n) for t in np.linspace(-2.0, 2.0, 9)]
            px = np.round(V.mm_to_px_array(cal["H_inv"], pts)).astype(int)
            ok = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            if not ok.any():
                continue
            g = gray[px[ok, 1], px[ok, 0]].astype(float)
            if float(np.max(g)) < 140:                                  # no bright paper beside it here (wood, shadow): not counted
                continue
            vals.append(float(np.max(g)))
            dark += float(np.min(g)) < 0.85 * float(np.max(g))          # paint darker than the paper beside it (blank paper: 0.95+)
        if len(vals) >= 0.5 * len(ss) and dark >= 0.5 * len(vals):
            seen += 1
    return seen >= max(1, len(lines) // 2)


def reusable_result(det, frame=None):
    """The saved probe result, when it was measured on THIS sheet (same place, today, its probe marks visible in the photo):
    painting new probes would put the lines on top of the old ones, where the photos cannot see new paint. None = no such result."""
    if not det or not os.path.isfile(PROBE_FILE):
        return None
    try:
        res = load_result(PROBE_FILE)
    except Exception:
        return None
    if result_problems(res, det) or marks_visible(frame, res) is False:
        return None
    return res


def sheet_probe_count(det):
    """How many probes were already painted on this sheet (also the failed ones): the next lines go beside them."""
    try:
        rec = json.load(open(SHEET_FILE))
    except Exception:
        return 0
    return 0 if result_problems(rec, det) else int(rec.get("rounds", 0))


def note_sheet_probe(det, rounds):
    json.dump({"paper_corners_mm": det["corners_mm"], "created_ts": time.time(), "rounds": int(rounds)}, open(SHEET_FILE, "w"))


def check_result_fresh(res, det, max_age_h=6.0, max_move_mm=3.0, force=False):
    """A saved result is used only on the sheet it was measured on. Refuses (SystemExit) when the paper has moved,
    the result is too old, or the result does not say where the paper was. force=True prints the warnings and goes on."""
    problems = result_problems(res, det, max_age_h, max_move_mm)
    if not problems:
        return True
    old = res.get("paper_corners_mm")
    if force and old and det:
        move = max(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(old, det["corners_mm"]))
        if move > 20.0:                                              # not "a little off": another sheet, or the paper was not found
            raise SystemExit(f"STOPPED: the paper found now is {move:.0f} mm from where the probes were measured - even with "
                             f"--force_probe_file this is not the same sheet, or the paper was not found correctly (look at "
                             f"paper_frame.png). Nothing was painted. (2026-11-13: a painted sheet was found 154 mm off and "
                             f"three passes were painted 37 mm small)")
    msg = "this probe result does not fit this sheet: " + "; ".join(problems) + \
          ". Run  python probe.py  on this sheet (each sheet gets one set of probes)."
    if not force:
        raise SystemExit(msg + "\n  --force_probe_file uses it anyway (not recommended).")
    print("WARNING (--force_probe_file): " + msg)
    return False


def lateral_offset(D, H_inv, p, touch_at=None):
    """Where the mark sits ACROSS its line: the centre of the difference across the line, in mm (+ = towards the inside normal).
    With touch_at (mm along the line where the brush first touches): only the first PROBE_OFFSET_TIP_MM after it, where only
    the tip paints. Deeper the brush leans / splays to one side (2026-11-10, sable5: the mark grew ~2 mm to one side), and the
    centre of the whole mark then says nothing about where the tip lands. None if the mark is too faint on this line."""
    L = float(p["length"])
    if touch_at is not None:
        tip = float(getattr(S, "PROBE_OFFSET_TIP_MM", 6.0))
        a, b = max(0.0, float(touch_at)), min(L, float(touch_at) + tip)
        if b - a >= 2.0:
            s_vals = np.arange(a, b + 1e-9, 0.25)
            t_vals = np.arange(-6.0, 6.0 + 1e-9, 0.1)
            I = _profiles(D, H_inv, p, s_vals, t_vals)
            I = I - np.median(I[:, np.abs(t_vals) > 4.5], axis=1, keepdims=True)
            peak = I.max(axis=1)
            strong = peak > 15.0
            if int(strong.sum()) >= 5:
                w = np.clip(I[strong], 0.0, None)
                tc = (w * t_vals[None, :]).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-9)
                return float(np.median(tc))
    s_vals = np.linspace(0.2 * L, 0.8 * L, 40)
    t_vals = np.arange(-12.0, 12.0 + 1e-9, 0.1)                     # wide: a mark 4-5 mm off its line must not reach the background band
    I = _profiles(D, H_inv, p, s_vals, t_vals)
    I = I - np.median(I[:, np.abs(t_vals) > 9.0], axis=1, keepdims=True)
    peak = I.max(axis=1)
    strong = peak > max(15.0, 0.5 * float(np.percentile(peak, 90)))
    if int(strong.sum()) < 5:
        return None
    w = np.clip(I[strong], 0.0, None)
    tc = (w * t_vals[None, :]).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-9)
    return float(np.median(tc))


def tool_offset_from_lines(D, H_inv, probes, results=None):
    """The shift of the whole pattern, from the four lines: each line sees the shift along its own normal (t_i = shift . n_i).
    One shift is fitted to all lines (least squares; with 4 lines also a common 'all marks inward' term, which is not applied).
    The scatter is how far the lines disagree with that fit (RMS), NOT the spread of the t_i (those differ by design).
    Returns ([dx, dy] mm, scatter mm) or (None, None)."""
    vals = []
    for i, p in enumerate(probes):
        r = results[i] if results is not None and i < len(results) else {}
        t = lateral_offset(D, H_inv, p, r.get("s_contact") if r.get("ok", True) else None)
        if t is not None:
            vals.append((t, np.array(p["normal"], float)))
    t = np.array([t for t, _ in vals])
    A = np.array([n for _, n in vals])
    if len(vals) < 3:
        # PROBE_COUNT = 2: one vertical and one horizontal line give the shift exactly, but nothing checks it (scatter 0)
        if len(vals) == 2 == len(probes) and abs(float(np.cross(A[0], A[1]))) > 0.7:
            sol = np.linalg.solve(A, t)
            return [round(float(sol[0]), 3), round(float(sol[1]), 3)], 0.0
        # left + right (parallel, opposite normals): t_i = s * (n_i . u) + c gives the shift s across the lines (c = the common
        # 'all marks inward' term, not applied); along the lines nothing is seen: no extra shift there, so the offset the probe
        # moves were already corrected by (the last probe's, added by the caller) stays
        if len(vals) == 2 == len(probes) and float(A[0] @ A[1]) < -0.7:
            u = A[0] / np.linalg.norm(A[0])
            s, _c = np.linalg.solve(np.array([[float(A[0] @ u), 1.0], [float(A[1] @ u), 1.0]]), t)
            sol = s * u
            return [round(float(sol[0]), 3), round(float(sol[1]), 3)], 0.0
        return None, None
    if len(vals) >= 4:
        A = np.hstack([A, np.ones((len(vals), 1))])
    sol, *_ = np.linalg.lstsq(A, t, rcond=None)
    scatter = float(np.sqrt(np.mean((t - A @ sol) ** 2)))
    return [round(float(sol[0]), 3), round(float(sol[1]), 3)], round(scatter, 3)


def offset_usable(off, scatter):
    """True when a measured tip offset is a real, consistent shift: not too large, and the lines agree with one shift."""
    return (off is not None and scatter is not None and float(np.hypot(off[0], off[1])) <= PROBE_OFFSET_MAX_MM
            and float(scatter) <= PROBE_OFFSET_SCATTER_MM)


def applied_offset_from_last_result():
    """The offset the last probe measured (the probe moves are corrected by it), or [0, 0]."""
    try:
        if os.path.isfile(PROBE_FILE):
            r = json.load(open(PROBE_FILE))
            o = r.get("tool_offset_mm")
            import settings as _S
            cal = getattr(_S, "CALIBRATION_FILE", None)
            if cal and os.path.isfile(cal) and os.path.getmtime(cal) > os.path.getmtime(PROBE_FILE):
                print("probe: the calibration is newer than the last probe result: its tip offset is not applied (0, 0)")
                return [0.0, 0.0]
            if o and offset_usable(o, r.get("tool_offset_scatter_mm")):
                return [float(o[0]), float(o[1])]
    except Exception:
        pass
    return [0.0, 0.0]


def same_touch_rule(results, spread=0.5):
    """Every line's touch by the SAME rule. A brush that stays on its tip for a while before its belly comes down (sable,
    2026-11-09 ko/81) had its tip phase taken for 'drop or tip hairs' on one line only: that line's touch went 1.5 mm below its
    first mark, the other's 0.4 - a fake 2 mm tilt, and that half of the sheet was painted 1.5 mm too deep (fat lines). When the
    lines' skips differ by more than `spread`, all lines use their first continuous mark instead."""
    ok = [r for r in results if r.get("ok") and "z_first" in r]
    skips = [r["z_first"] - r["z_contact"] for r in ok]
    if len(ok) < 2 or max(skips) - min(skips) <= spread:
        return
    for r in ok:
        r["z_contact"], r["s_contact"] = r["z_first"], r["s_first"]
        r["flags"].append("touch = first continuous mark (the lines' tip phases differed too much to skip them)")
    print(f"probes: the lines' tip phases before the brush widened differ ({', '.join(f'{s:.2f}' for s in skips)} mm): "
          f"the touch is taken at the first continuous mark on every line, so they are measured alike")


def analyse(frame1, frame2, plan, cal, det_poly, contact_guess):
    probes = plan["probes"]
    D = ink_difference(frame1, frame2, det_poly)
    results = [measure_line(D, cal["H_inv"], p) for p in probes]
    same_touch_rule(results)
    above = [r["name"] for r in results if r.get("contact_above_range")]
    below = [r["name"] for r in results if r.get("contact_below_range")]
    steps = measure_steps(D, cal["H_inv"], plan["steps"]) if plan.get("steps") else None
    sol = None if (above or below) else solve(results, probes, plan["pf"], steps=steps)
    if steps:
        print("short strokes (landed like artwork lines):  " + "  ".join(f"Z {s_['z']:.2f}:{s_['w']:.2f}mm" for s_ in steps))
    if sol is not None:
        off, scat = tool_offset_from_lines(D, cal["H_inv"], probes, results)
        if off is not None:
            prev = plan.get("applied_offset", [0.0, 0.0])
            off = [round(off[0] + prev[0], 3), round(off[1] + prev[1], 3)]
            sol["tool_offset_mm"] = off
            sol["tool_offset_scatter_mm"] = scat
            print(f"paint lands {off[0]:+.2f}, {off[1]:+.2f} mm from where the machine is told (measured from the photo; the lines "
                  f"disagree by {scat:.2f} mm RMS) -> " + ("USED" if offset_usable(off, scat) else
                  f"NOT used (limits: {PROBE_OFFSET_MAX_MM:g} mm, {PROBE_OFFSET_SCATTER_MM:g} mm RMS in settings.py)"))
    print_report(probes, results, sol, contact_guess)
    if sum("no paint seen" in " ".join(r["flags"]) for r in results) >= max(3, len(results) - 1):
        print("\nNO PAINT on (nearly) all lines. Two possible causes: (1) the brush has no paint: look at the dish, is there paint, did the brush take it up? "
              f"(2) the brush touches only below the lowest height (Z {probes[0]['z_end']:.2f}): then the paint is fine and the line must go "
              "deeper. Check probe_result.png before you change anything.")
    if above or below:
        # NOT used: a fit to the other lines would be biased if the touch lies outside the line on some sides
        msg = "\nRESULT NOT USED: "
        if above:
            msg += (f"on {len(above)} line(s) ({', '.join(above)}) the brush already marked at the start, so the touch is above the line. "
                    f"Set PROBE_ABOVE_MM = {PROBE_ABOVE_MM + 1.0:g} in settings.py and probe again. ")
        if below:
            msg += (f"On {len(below)} line(s) ({', '.join(below)}) the mark never reached {PROBE_CONTACT_WIDTH_MM:g} mm at the lowest height "
                    f"(Z {probes[0]['z_end']:.2f}). Is there paint on the brush? Or the brush is mounted too high for this paper.")
        print(msg)
    return probes, results, sol


def contact_guess_from(cfg):
    """Where the paint touches, to start the ramps from: the last good probe result if there is one, else the settings.
    A machine whose Z 0 is set by hand at the touch on every sheet (ZERO_AT_TOUCH) expects the touch at 0."""
    if getattr(S, "ZERO_AT_TOUCH", False):
        return 0.0
    try:
        if os.path.exists(PROBE_FILE):
            with open(PROBE_FILE, encoding="utf-8") as f:
                c = json.load(f).get("contact_center")
            if c is not None:
                nudge = 0.0                                          # what the user had to correct by hand on that sheet
                zf = os.path.join(os.path.dirname(PROBE_FILE), "z_nudge.json")
                if bool(getattr(S, "PROBE_GUESS_WITH_NUDGE", True)) and os.path.isfile(zf):
                    with open(zf, encoding="utf-8") as f:
                        z = json.load(f)
                    nudge = float(z.get("dz", 0.0) or 0.0) or float(z.get("was", 0.0) or 0.0)
                if nudge:
                    print(f"probe: start guess {float(c):.2f} {nudge:+.2f} (your Z correction on the last sheet) = {float(c) + nudge:.2f}")
                return float(c) + nudge
    except Exception:
        pass
    return float(cfg["z_paint"])


def _set_status(text):
    global LAST_STATUS
    LAST_STATUS = text


def pick_dish(pools, color, cfg):
    near = lambda p: np.hypot(p["center_mm"][0] - cfg["dip_x"], p["center_mm"][1] - cfg["dip_y"]) <= cfg["palette_radius"]
    ok = [p for p in pools if p["roundness"] >= cfg["min_roundness"] and p["area_mm2"] >= cfg["min_pool_area"] and near(p)]
    if color == "black":                                         # black: the dark pool (vision.find_pools marks it)
        cands = sorted([p for p in ok if p.get("dark")], key=lambda p: -p["area_mm2"])
    elif color == "auto":                                        # the DARKEST paint in a proper dish (dark blue, brown, black ...)
        cands = sorted(ok, key=lambda p: float(np.mean(p.get("bgr", (255, 255, 255)))))
    elif color in PT.COLOR_HUES:
        # the pool nearest in hue to the colour, like the painting matches its dishes (paint.assign_dishes): a dark blue at hue 102
        # is closer to the CYAN family centre than to blue's, so asking for the family name refused it (2026-11-12). Within 22
        # hue steps; a dark pool never counts as a colour
        centre = {n: np.mean([0.5 * (lo + hi) for lo, hi in r]) if n != "red" else 0.0 for n, r in PT.COLOR_HUES.items()}[color]
        cands = [p for p in ok if not p.get("dark") and V.hue_distance(p["hue"], centre) <= 22.0]
        cands.sort(key=lambda p: (V.hue_distance(p["hue"], centre) + 0.1 * abs(200.0 - p.get("sat", 200.0))))
    else:
        # the coloured pool NEAREST in colour to the named colour (not "its hue is in the blue range": a lilac at 128 passed as
        # blue and the probes were painted lilac); a dark pool never counts as a colour
        centre = {n: np.mean([0.5 * (lo + hi) for lo, hi in r]) if n != "red" else 0.0 for n, r in PT.COLOR_HUES.items()}.get(color)
        cands = [p for p in ok if not p.get("dark") and PT.nearest_hue_name(p["hue"]) == color]
        if centre is not None:
            cands.sort(key=lambda p: (V.hue_distance(p["hue"], centre) + 0.1 * abs(200.0 - p.get("sat", 200.0))))
    if not cands:
        seen = "\n".join(f"    {PT.hue_name(p['hue']):7s} X {p['center_mm'][0]:5.0f} Y {p['center_mm'][1]:5.0f}  area {p['area_mm2']:5.0f} mm2  "
                         f"roundness {p['roundness']:.2f}" for p in pools) or "    nothing"
        raise SystemExit(f"no {color} paint dish found for the probes. The camera sees:\n{seen}\n  Put paint in the dish or use --color / PROBE_COLOR.")
    p = cands[0]
    return p["center_mm"][0], p["center_mm"][1], p["radius_mm"]


def probe_problems(probes, corners_mm, lo_mm, hi_mm):
    """Each probe line must lie INSIDE the sheet, at least lo_mm from every edge, and its own edge must be no further than
    hi_mm away all along (so a line cannot sit in the artwork). corners_mm: tl, tr, br, bl in machine mm.
    Returns a list of problems (empty = all good)."""
    C = np.array(corners_mm, float)
    area = 0.5 * sum(C[i, 0] * C[(i + 1) % 4, 1] - C[(i + 1) % 4, 0] * C[i, 1] for i in range(4))
    sign = 1.0 if area > 0 else -1.0
    own_edge = {"top": 0, "right": 1, "bottom": 2, "left": 3}

    def dist_to_edge(q, i):
        a_, b_ = C[i], C[(i + 1) % 4]
        e = b_ - a_
        cross = e[0] * (q[1] - a_[1]) - e[1] * (q[0] - a_[0])
        return sign * cross / max(np.linalg.norm(e), 1e-9)

    problems = []
    for p in probes:
        s_ = np.array(p["start"], float); d = np.array(p["dir"], float); L = float(p["length"])
        pts = [s_ + d * t for t in np.linspace(0.0, L, int(L) + 1)]
        inside_min = min(min(dist_to_edge(q, i) for i in range(4)) for q in pts)
        own = [dist_to_edge(q, own_edge[p["name"].split()[0]]) for q in pts]
        if inside_min < lo_mm:
            what = "leaves the paper" if inside_min < 0 else "is too close to the paper edge"
            problems.append(f"'{p['name']}' {what} (closest margin {inside_min:+.1f} mm, needs at least {lo_mm:.1f})")
        elif max(own) > hi_mm:
            problems.append(f"'{p['name']}' is {max(own):.1f} mm inside its edge (at most {hi_mm:.1f}): it would be on the artwork")
    return problems


def run_probes(machine, cfg, frame, det, yes=False, color=None, ask=True, question="Paint the probes now?  [y/N] "):
    """Paints the four long lines (a dip before each), photographs, measures. Returns the result dict (saved to PROBE_FILE) or None.
    cfg heights are machine Z. The machine must be homed and parked."""
    _set_status("")
    cal = V.load_calibration()
    pf = cfg.get("paper_frame") or V.paper_frame(det, cal["H"])
    guess = contact_guess_from(cfg)
    used = color or PROBE_COLOR
    dish = None
    import settings as _S0
    if getattr(_S0, "CUP_FILE", "cups.json") is not None:            # the 12-cup palette: its cups are the dishes
        import cups as CUPS
        if not cfg.get("cups"):
            cfg["cups"] = CUPS.choose(frame, cal["H"], cal["H_inv"], det["corners_px"])
        if not cfg.get("cups"):
            raise SystemExit("PROBE STOPPED: the 12-cup palette was not found (is the toolhead out of the camera picture? "
                             "cups_detect.png). Without a palette set CUP_FILE = None in settings.py.")
        dish = CUPS.pick(cfg["cups"], used)
        if dish is None:
            raise SystemExit("PROBE STOPPED: every cup looks EMPTY (cups_detect.png)")
    if dish is None:
        pools = V.find_pools(frame, cal["H"], det["corners_px"])
        try:
            dish = pick_dish(pools, used, cfg)
        except SystemExit:
            if used == "black" and float(cfg.get("dip_x") or 0) + float(cfg.get("dip_y") or 0) > 0:
                # (2026-12-06) as the painting does: black without a dark dish the camera sees dips at DIP_X / DIP_Y - never
                # another colour's dish (the mini: the probe took the dry blue cup)
                print(f"probes: no dark dish seen; black is dipped at DIP_X / DIP_Y (X {cfg['dip_x']:.1f} Y {cfg['dip_y']:.1f})")
                dish = (float(cfg["dip_x"]), float(cfg["dip_y"]), 8.0)
            elif used == PROBE_COLOR:
                raise
            else:
                print(f"probes: no {used} paint dish with paint in it; probing with {PROBE_COLOR} instead (PROBE_COLOR in settings.py)")
                used = PROBE_COLOR
                dish = pick_dish(pools, used, cfg)
    slot = max(sheet_probe_count(det), 1 if reusable_result(det, frame) else 0)
    if slot:
        print(f"this sheet already has {slot} set(s) of probe lines: the new lines go where the edges are still free")
    print(f"probe lines {ramp_length():.0f} mm: the last brush painted about {paint_reach_mm():.0f} mm after the touch on one dip, "
          f"so the ramp reaches {PROBE_BELOW_MM:g} mm below the expected touch within that")
    probes = plan_probes_on_sheet(det["corners_mm"], guess, slot, frame=frame)
    print(paper_check_text(probes, det["corners_mm"]))
    import settings as _S
    inset_s = float(getattr(_S, "PROBE_INSET_MM", 5.0))
    problems = probe_problems(probes, det["corners_mm"], 0.5 * inset_s, inset_s + 5.0)
    if problems:
        raise SystemExit("PROBE STOPPED before the machine moved: " + "; ".join(problems) +
                         ". The sheet and the probe plan disagree. Nothing was painted.")
    applied = applied_offset_from_last_result()
    steps = plan_step_row(det["corners_mm"], guess, slot, frame=frame)
    code = PT.shift_gcode_xy(build_gcode(probes, dish, cfg, guess, steps), -applied[0], -applied[1])
    if applied != [0.0, 0.0]:
        print(f"probe moves corrected by the last measured offset: ({-applied[0]:+.2f}, {-applied[1]:+.2f}) mm")
    cv2.imwrite(BEFORE, frame)
    plan = {"probes": probes, "pf": pf, "dish": list(dish), "contact_guess": guess, "applied_offset": applied, "steps": steps}
    json.dump(plan, open(PLAN, "w"), indent=1)
    lengths = ", ".join(f"{p['name']} {p['length']:.0f}" for p in probes)
    print(f"\nPROBES: {len(probes)} long lines inside the margin (mm: {lengths}), each going down from Z {probes[0]['z_start']:.2f} (air) "
          f"to Z {probes[0]['z_end']:.2f}; dish {used} at X {dish[0]:.0f} Y {dish[1]:.0f}; about {len(probes) * 1.0:.0f} min")
    if steps:
        print(f"        + {len(steps['strokes'])} strokes along a free edge, landed and held like artwork lines, Z {steps['strokes'][0]['z']:.2f} "
              f"-> {steps['strokes'][-1]['z']:.2f} (they give the touch height and the width curve)")
    plan_path = plan_picture(frame, probes, dish, cal, "probe_plan.png", det, steps)
    if not yes:
        # shown also when not asked (PROBE_ASK = False): the probe then starts right away, the picture is to look at
        print("Look at probe_plan.png: red lines = the probe lines (inside the margin), blue circle = the paint dish.")
        if plan_path:
            PT.show_picture(plan_path)
    if ask and not yes and input(question).strip().lower() not in ("y", "yes", "j", "ja", "d", "da"):
        print("probes skipped: the profile / settings contact is used.")
        _set_status("you answered N to 'Paint the probes now?'")
        return None
    attempt, deep_tries, next_guess, why = 0, 0, None, ""
    while True:
        if attempt > 0:
            guess = next_guess if next_guess is not None else guess + PROBE_RETRY_MM
            cap = V.open_camera()
            frame, live = PT.capture_fresh(cap)                       # the paper now carries the earlier marks: they become the 'before'
            cap.release()                                             # ... and the new lines go where the edges are still free
            cv2.imwrite(BEFORE, frame)
            probes = plan_probes_on_sheet(det["corners_mm"], guess, slot + attempt, frame=frame)
            steps = plan_step_row(det["corners_mm"], guess, slot + attempt, frame=frame)
            code = PT.shift_gcode_xy(build_gcode(probes, dish, cfg, guess, steps), -applied[0], -applied[1])
            plan = {"probes": probes, "pf": pf, "dish": list(dish), "contact_guess": guess, "applied_offset": applied, "steps": steps}
            json.dump(plan, open(PLAN, "w"), indent=1)
            print(why or (f"\nRETRY {attempt}: some lines touched at their start, so the start is raised by {PROBE_RETRY_MM:.1f} mm "
                          f"(to Z {guess + PROBE_ABOVE_MM:.2f}) and all lines are painted again, beside the first ones"))
            next_guess, why = None, ""
        note_sheet_probe(det, slot + attempt + 1)
        if not PT.stream_gcode(machine, code, cfg):
            raise SystemExit("probe painting was stopped.")
        PT.go_to_snapshot(machine, cfg)
        time.sleep(1.5)
        cap = V.open_camera()
        frame2, live = PT.capture_fresh(cap)
        cap.release()
        cv2.imwrite(AFTER, frame2)
        probes, results, sol = analyse(frame, frame2, plan, cal, det["corners_px"], guess)
        note_reach(probes, results)                                # how far one dip lasted: the next probe's ramp is made for it
        report_picture(frame2, probes, results, cal, "probe_result.png", sol, plan.get("steps"))
        print("picture: probe_result.png (yellow = the lines, red cross = the touch point on each line, with its Z)")
        if sol is not None:
            res = save_result(sol, probes, results, det)
            # TOO LITTLE DEPTH MEASURED (2026-11-24: a new brush touched 3 mm lower than the last sheet's probe said, a third of
            # every line ran in the air and the paint ran out 2 mm below the touch -> widest mark 2.7 mm, the whole picture thin):
            # paint the lines once more, beside the first ones, with the ramp started from the touch just measured
            depth_ = float(res.get("max_depth") or 0.0)
            min_d = float(getattr(S, "PROBE_MIN_DEPTH_MM", 3.0))
            if depth_ < min_d and deep_tries < int(getattr(S, "PROBE_DEEP_RETRIES", 1)) and res.get("contact_center") is not None:
                deep_tries += 1
                attempt += 1
                next_guess = float(res["contact_center"])
                why = (f"\nRETRY {attempt}: only {depth_:.1f} mm below the touch was measured (PROBE_MIN_DEPTH_MM {min_d:g}); the touch "
                       f"is at Z {next_guess:.2f}, {guess - next_guess:+.2f} mm from the guess {guess:.2f}. All lines are painted again, "
                       f"beside the first ones, from Z {next_guess + PROBE_ABOVE_MM:.2f}")
                continue
            if depth_ < min_d:
                print(f"\nWARNING: only {depth_:.1f} mm below the touch was measured (PROBE_MIN_DEPTH_MM {min_d:g}): the widest marks "
                      f"({float(res.get('w_max') or 0):.1f} mm) set the limit for the whole picture.")
            bad = touch_width_problem(res)
            if bad:
                print(f"\nWARNING: {bad}. The lines are entered at a slant (LINE_LEAD_IN_MM), so the starts stay clean, "
                      f"but the marks may come out a bit wide.")
            return res
        touched = [p["name"] for p, r in zip(probes, results) if "already" in json.dumps(r).lower()]
        if not touched or attempt >= PROBE_RETRIES:
            print("no usable result: see the notes in the table.")
            _set_status("the probes were painted but gave no usable result (see the table above)")
            return None
        attempt += 1


def main(argv=None):
    import sys
    if argv is None and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        print("probe.py does not take a picture or an output file.\n"
              "  To paint the artwork (with the probe first):   python paint.py men.png out.gcode\n"
              "  To run only the probe:                          python probe.py")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan_only", action="store_true", help="plan and show, never touch the machine")
    ap.add_argument("--yes", action="store_true", help="do not ask")
    ap.add_argument("--analyse", action="store_true", help="measure again from the saved pictures, no camera, no machine")
    ap.add_argument("--color", default=PROBE_COLOR, help=f"colour of the paint dish (default {PROBE_COLOR}; a dark colour shows best)")
    a = ap.parse_args(argv)
    cal = V.load_calibration()
    cfg = PT.default_config()
    if getattr(S, "Z_OFFSET", None) is not None:
        contact = float(S.Z_OFFSET)
    elif getattr(S, "BRUSH_PROFILE", None):
        contact = float(BP.load(BP.find(S.BRUSH_PROFILE))["z_offset"])
    else:
        contact = float(S.TOUCH_Z)
    cfg["z_offset"] = contact
    for key in ("z_paint", "z_low", "z_high", "z_wipe_exit", "dip_z"):
        cfg[key] += contact
    if a.analyse:
        plan = json.load(open(PLAN))
        f1, f2 = cv2.imread(BEFORE), cv2.imread(AFTER)
        det = V.clip_to_reach(V.detect_paper(f1, cal["H"], cal["H_inv"], calib_mm=cal["mm_pts"]))
        probes, results, sol = analyse(f1, f2, plan, cal, det["corners_px"], plan.get("contact_guess", contact))
        report_picture(f2, probes, results, cal, "probe_result.png", sol, plan.get("steps"))
        if sol is not None:
            save_result(sol, probes, results, det)
            print(f"saved {PROBE_FILE}")
        return
    machine = None
    if not a.plan_only:
        machine = PT.connect_and_home(cfg)
        PT.go_to_snapshot(machine, cfg)
    cap = V.open_camera()
    frame, live = PT.capture_fresh(cap)
    cap.release()
    det = V.clip_to_reach(V.detect_paper(frame, cal["H"], cal["H_inv"], calib_mm=cal["mm_pts"]))
    if det is None:
        raise SystemExit("no paper found in the picture (is the toolhead in view?)")
    cfg["paper_frame"] = V.paper_frame(det, cal["H"])
    if a.plan_only:
        pf = cfg["paper_frame"]
        slot = max(sheet_probe_count(det), 1 if reusable_result(det, frame) else 0)
        probes = plan_probes_on_sheet(det["corners_mm"], contact, slot, frame=frame)
        pools = V.find_pools(frame, cal["H"], det["corners_px"])
        dish = pick_dish(pools, a.color, cfg)
        plan_path = plan_picture(frame, probes, dish, cal, "probe_plan.png", det, plan_step_row(det["corners_mm"], contact, slot, frame=frame))
        print(f"plan picture: probe_plan.png ({len(probes)} lines, dish {a.color} at X {dish[0]:.0f} Y {dish[1]:.0f}); the machine was not touched.")
        return
    try:
        res = run_probes(machine, cfg, frame, det, yes=a.yes, color=a.color)
        if res is not None:
            print(f"\nresult saved: {PROBE_FILE}  (paint.py --probe_file {os.path.basename(PROBE_FILE)} uses it)")
    finally:
        if machine is not None:
            machine.disconnect()


if __name__ == "__main__":
    main()
