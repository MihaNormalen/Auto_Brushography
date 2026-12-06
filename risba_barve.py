"""risba_barve.py - a one-colour drawing becomes a drawing in colour, stroke by stroke (2026-12-06, the user's idea).

    python risba_barve.py <drawing> <out.png> --barvanje tutti|prostor|komplement [--vrsta opaque|transparent] [--barva N] [--foto photo]

Every stroke (a connected mark of ink) gets ONE paint of the palette (eva_portret.cup_choices: the filled cups of one kind, no
whites), so paint.py paints the drawing colour by colour as layers and washes the brush in between. The rule is the stroke's ROLE:
  tutti      - tutti frutti: a random paint for every stroke;
  prostor    - colour space (Itten's warm-cold contrast, Leonardo's bluish distance): the paints ranked from ADVANCING (warm, dark:
               strong against the white paper) to RECEDING (cold, light); the near planes take the advancing ones, the far the
               receding. Planes from the depth of the photo; without a photo the perspective rule: lower in the picture = nearer;
  komplement - the grammar of the line: the strong strokes (long, near: the contours) in one paint (--barva, or the most
               advancing colour), the weak ones (hatching, detail) in its complement - the paint farthest round the hue circle."""
import math
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
STRONG_SHARE = 0.25            # komplement: the strongest quarter of the strokes (by weight) are the contours


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else default


def advance(rgb):
    """how much a paint comes forward on white paper: warmth (Itten: orange warm, blue-green cold) and darkness, 0..1."""
    hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
    L = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0][0] / 255.0
    warm = 0.5 if hsv[1] < 40 else (1 + math.cos(2 * math.pi * (float(hsv[0]) - 15) / 180)) / 2
    return 0.5 * warm + 0.5 * (1 - L)


def hue_of(rgb):
    hsv = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
    return None if hsv[1] < 40 else float(hsv[0])


def colour(src, dst, mode, kind="opaque", first=None, depth=None, seed=None):
    import eva_portret as EP
    paints = [c for c in EP.cup_choices() if c["kind"] == kind]
    if not paints:
        sys.exit(f"no filled {kind} cups")
    rgb = {c["n"]: tuple(int(c["css"][i:i + 2], 16) for i in (1, 3, 5)) for c in paints}
    g = cv2.imread(src, 0)
    H, W = g.shape
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink > 0
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    area = np.maximum(np.bincount(lab.ravel(), minlength=n).astype(float), 1)
    if depth is not None:                                         # bright = near
        d = cv2.resize(depth, (W, H), interpolation=cv2.INTER_AREA).astype(float)
        d = (d - np.percentile(d, 2)) / max(1.0, np.percentile(d, 98) - np.percentile(d, 2))
    else:                                                         # the perspective rule: lower = nearer
        d = np.repeat(np.linspace(0, 1, H)[:, None], W, axis=1)
    near = np.bincount(lab.ravel(), weights=np.clip(d, 0, 1).ravel(), minlength=n) / area
    pick = np.zeros(n, int)
    ranked = sorted(paints, key=lambda c: -advance(rgb[c["n"]]))  # advancing ... receding
    if mode == "tutti":
        rnd = random.Random(seed)
        pick[1:] = [rnd.choice(paints)["n"] for _ in range(n - 1)]
        why = "a random paint per stroke"
    elif mode == "prostor":
        k = min(4, len(ranked))
        chosen = [ranked[int(round(i))] for i in np.linspace(0, len(ranked) - 1, k)]
        edges = np.quantile(near[1:], np.linspace(0, 1, k + 1)[1:-1]) if n > 1 else []
        plane = np.searchsorted(edges, near)                      # 0 far ... k-1 near
        pick = np.array([chosen[k - 1 - p]["n"] for p in plane])
        why = "near -> far: " + ", ".join(c["name"] for c in chosen)
    elif mode == "komplement":
        a = next((c for c in paints if str(c["n"]) == str(first)), None) or next(c for c in ranked if hue_of(rgb[c["n"]]) is not None)
        ha = hue_of(rgb[a["n"]])
        others = [c for c in paints if c is not a and hue_of(rgb[c["n"]]) is not None]
        b = max(others, key=lambda c: min(abs(hue_of(rgb[c["n"]]) - ha), 180 - abs(hue_of(rgb[c["n"]]) - ha))) if ha is not None and others else ranked[-1]
        from skimage.morphology import skeletonize
        length = np.maximum(np.bincount(lab[skeletonize(ink)], minlength=n).astype(float), np.sqrt(area))
        weight = length * (0.35 + 0.65 * near)
        cut = np.quantile(weight[1:], 1 - STRONG_SHARE) if n > 1 else 0
        pick = np.where(weight >= cut, a["n"], b["n"])
        why = f"contours {a['name']}, the rest in its complement {b['name']}"
    else:
        sys.exit(f"unknown --barvanje {mode} (tutti, prostor, komplement)")
    out = np.full((H, W, 3), 255, np.uint8)
    for c in paints:
        m = np.isin(lab, np.where(pick == c["n"])[0]) & ink
        out[m] = rgb[c["n"]][::-1]
    cv2.imwrite(dst, out)
    used = sorted(set(int(x) for x in pick[1:]))
    print(f"barvanje {mode} ({kind}): {n - 1} strokes, {len(used)} paints = {len(used)} layers, washed between; {why} -> {dst}")
    return dst


def main():
    if len(sys.argv) < 3 or sys.argv[1].startswith("--"):
        sys.exit(__doc__)
    foto = arg("--foto")
    depth = None
    if foto:
        import risba_poenostavi as RP
        depth = RP.depth_of(foto)
    colour(sys.argv[1], sys.argv[2], arg("--barvanje", "tutti"), arg("--vrsta", "opaque"), arg("--barva"), depth)


if __name__ == "__main__":
    main()
