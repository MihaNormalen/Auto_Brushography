"""paleta_mini_cups.py - the mini's cups_mini.json + rinse_mini.json from the palette's design (paleta_mini.py) and its place
measured by the camera (ko/paleta_mini_polozaj.json, with the picture it was measured on: the REFERENCE).

AUTOMATIC (2026-12-08): at the start of every job (paint.py, PALETTE_FOLLOW) follow() matches the camera's view to the reference
view by the fixed board and the camera calibration follows it (zoom / pan / focus / a bump). The cups and the rinser stay where
they were measured on the machine. A new calibrate_dots.py makes a new reference pair (set_reference).

    python paleta_mini_cups.py [picture]      the files from that picture (default: the camera now), no shift
"""
import json
import os
import time

import cv2
import numpy as np

import cups as C
import settings as S

HERE = os.path.dirname(os.path.abspath(__file__))
PLACE = os.path.join(HERE, "ko", "paleta_mini_polozaj.json")


def _cal():
    return np.load(os.path.join(HERE, getattr(S, "CALIBRATION_FILE", "calibration_mini.npz")))


def build(frame, shift=(0.0, 0.0), quiet=False):
    """cups_mini.json + rinse_mini.json: the measured places moved by `shift` (mm), colours read in `frame`."""
    P = json.load(open(PLACE))
    sx, sy = float(shift[0]), float(shift[1])
    mv = lambda p: [round(p[0] + sx, 2), round(p[1] + sy, 2)]
    cups_xy = [mv(c) for c in P["cups"]]
    xs = sorted({c[0] for c in cups_xy})
    rows = sorted({c[1] for c in cups_xy}, reverse=True)              # the row nearest the paper first: opaque
    ctr = [float(np.mean(xs)), float(np.mean(rows))]
    cs = {"source": "paleta_mini (design + camera)", "date": time.strftime("%Y-%m-%d %H:%M"), "shift": [0.0, 0.0],
          "palette_shift_mm": [round(sx, 2), round(sy, 2)], "u": [1.0, 0.0], "to_paper": [0.0, 1.0],
          "pieces": [{"c": ctr, "fit": [1, 0, 0]}] * 2, "cups": [], "dips": {}, "deeper": {}, "used": {}}
    old = C.load() or {}
    for k in ("dips", "deeper", "used"):                               # the cups' history stays
        cs[k] = old.get(k, {}) or {}
    for kind, y in zip(("opaque", "transparent"), rows):
        for a, x in enumerate(xs):
            cs["cups"].append({"kind": kind, "xy": [x, y], "along": a, "n": len(cs["cups"]) + 1})
    stir = float(getattr(S, "CUP_STIR_MM", 2.0))
    y_min = float(getattr(S, "MACHINE_Y_MIN", 0.0)) + stir + 1.3        # the stir circle + the dip jitter stay above Y 0
    y_max = float(getattr(S, "MACHINE_Y_MAX", 150.0)) - stir - 1.3
    b_in = float(getattr(S, "CUP_INSIDE_MM", (18.5, 16.2))[1]) / 2
    for c in cs["cups"]:
        y = c["xy"][1]
        if y < y_min or y > y_max:                                     # dip in the part of the cup the machine reaches
            c["xy_centre"], c["xy"] = list(c["xy"]), [c["xy"][0], min(max(y, y_min), y_max)]
            if abs(c["xy"][1] - y) > b_in - stir - 0.5:                # that part is too small for a dip: not used
                c["unreachable"] = True
    C.read_colours(frame, _cal()["H_inv"], cs)
    json.dump(cs, open(os.path.join(HERE, S.CUP_FILE), "w"), indent=1)
    rim = P["rim_mm"] - float(getattr(S, "RINSE_PAPER_MM", 0.15))
    r = {"source": "paleta_mini (design + camera)", "touch_z": 0.0, "rim_z": rim,
         "slot": [mv([P["rinser_x"][0] + 6, P["rinser"][1]]), mv([P["rinser_x"][1] - 6, P["rinser"][1]])],
         "slot_z": [rim - S.RINSE_SCRUB_BELOW_RIM_MM] * 2, "blot": mv(P["blotter"]), "blot_z": rim - S.BLOT_BELOW_RIM_MM,
         "seen_bigger_by": S.RINSE_SEEN_BIGGER, "date": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(r, open(os.path.join(HERE, S.RINSE_FILE), "w"), indent=1)
    gone = [c["n"] for c in cs["cups"] if c.get("unreachable")]
    if not quiet:
        print(f"palette: cups and rinser placed (shift {sx:+.1f} / {sy:+.1f} mm from where it was measured)")
    if gone:
        print(f"\n   *** palette: cups {gone} are OUT OF THE MACHINE'S REACH where the palette is now (it moved by {sx:+.1f} / "
              f"{sy:+.1f} mm): they are not used. Push the palette back towards the paper. ***\n")
    return cs


REF_CAL = os.path.join(HERE, "calibration_mini_ref.npz")   # the calibration that belongs to the reference picture (P["reference"])


def register(frame):
    """The camera's view now -> the reference view, by the fixed board (SIFT points, RANSAC: the moving gantry drops out).
    Returns (G 3x3: picture now -> reference picture, inliers) or (None, inliers) when it is not recognised."""
    ref = cv2.imread(os.path.join(HERE, json.load(open(PLACE))["reference"]), cv2.IMREAD_GRAYSCALE)
    now = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    ka, da = sift.detectAndCompute(ref, None)
    kb, db = sift.detectAndCompute(now, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(db, da, k=2) if m.distance < 0.7 * n.distance]
    if len(good) < 40:
        return None, len(good)
    G, inl = cv2.findHomography(np.float32([kb[m.queryIdx].pt for m in good]), np.float32([ka[m.trainIdx].pt for m in good]),
                                cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    return (G if n >= 40 else None), n


def follow(frame):
    """(12-08) At the start of every job: the camera's view is matched to the reference view by the fixed board, and the camera
    calibration follows it (a zoom, pan or focus change, or a bumped camera, never shifts the paper or the cups again). The cups
    and the rinser stay where they were measured on the machine. Changes only what the camera sees, never the machine."""
    try:
        G, n = register(frame)
    except Exception as e:
        print(f"camera view: not matched ({e}); the saved calibration is used")
        return None
    if G is None:
        print(f"camera view: the board is not recognised ({n} points): the saved calibration is used")
        return None
    path = os.path.join(HERE, getattr(S, "CALIBRATION_FILE", "calibration_mini.npz"))
    d, ref = dict(np.load(path)), np.load(REF_CAL)
    H = np.asarray(ref["H"], float) @ G
    c = np.float32([[[frame.shape[1] / 2, frame.shape[0] / 2]]])
    moved = float(np.linalg.norm(cv2.perspectiveTransform(c, H) - cv2.perspectiveTransform(c, np.asarray(d["H"], float))))
    if moved > 0.3:
        d["H"], d["H_inv"] = H, np.linalg.inv(H)
        d["pixel_pts"] = cv2.perspectiveTransform(np.float32(d["mm_pts"]).reshape(-1, 1, 2), d["H_inv"]).reshape(-1, 2)
        np.savez(path, **d)
        print(f"camera view: changed ({moved:.1f} mm in the middle; {n} board points) - the calibration follows it")
    return build(frame, (0.0, 0.0), quiet=True)


def set_reference(frame):
    """After a new calibration (calibrate_dots.py): this picture and that calibration become the reference pair."""
    ref = os.path.join("ko", "kamera_ref.jpg")
    cv2.imwrite(os.path.join(HERE, ref), frame)
    P = json.load(open(PLACE))
    P["reference"] = ref
    json.dump(P, open(PLACE, "w"), indent=1)
    import shutil
    shutil.copy2(os.path.join(HERE, getattr(S, "CALIBRATION_FILE", "calibration_mini.npz")), REF_CAL)
    print("camera view: this picture + the new calibration are now the reference")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        f = cv2.imread(sys.argv[1])
    else:
        import vision as V
        cap = V.open_camera()
        for _ in range(10):
            ok, f = cap.read()
        cap.release()
    build(f)
