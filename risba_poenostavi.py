"""risba_poenostavi.py - a drawing made simpler for a TIME BUDGET, before paint.py (2026-12-06).

    python risba_poenostavi.py <drawing> [out.png] [--min 12] [--foto photo.jpg]

The general rule (a drawing, not a portrait rule): every stroke (a connected mark of ink) gets a weight
    weight = its length  x  its plane (near 1.0 ... far 0.35, from the depth of the photo when there is one)
The strongest strokes are kept until the time budget is full (time = per mark + per length, measured on the brushograph). Dots and crumbs go first, so the drawing keeps its big lines.
LINE WEIGHT: the strongest fifth is drawn thicker, the weakest third thinned to its centre line, so the line is not even."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# the time of a stroke = a lift-travel-lower + its length (2026-12-06, portret_dominik_risba: 2520 marks, 33.8 picture widths
# of line, about 45 min with 62 dips -> 0.5 s a mark + 42.6 s per picture width of line)
TIME_PER_MARK_S = 0.5
TIME_PER_WIDTH_S = 42.6
FAR_WEIGHT = 0.35                 # the weight of a stroke in the farthest plane (near = 1)
THICK_SHARE, THIN_SHARE = 0.20, 0.33


def arg(name, default):
    a = sys.argv
    return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else default


def depth_of(photo):
    """the depth of the photo (bright = near), from ComfyUI (Depth Anything V2), kept in ko/comfy/<name>_volumen/globina.png."""
    name = os.path.splitext(os.path.basename(photo))[0]
    out = os.path.join(HERE, "ko", "comfy", name + "_volumen")
    f = os.path.join(out, "globina.png")
    if not os.path.isfile(f) or os.path.getmtime(f) < os.path.getmtime(photo):
        os.makedirs(out, exist_ok=True)
        try:
            import comfy_client as CC
            w = {"1": {"class_type": "LoadImage", "inputs": {"image": "x"}},
                 "2": {"class_type": "DepthAnythingV2Preprocessor", "inputs": {"image": ["1", 0], "resolution": 768, "ckpt_name": "depth_anything_v2_vitl.pth"}},
                 "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "globina"}}}
            CC.run(w, photo, f, wait_s=600)
        except BaseException as e:
            print(f"poenostavi: no depth ({e}) - by length only")
            return None
    return cv2.imread(f, 0)


def simplify(src, dst, minutes=12.0, depth=None):
    from skimage.morphology import skeletonize
    g = cv2.imread(src, 0)
    H, W = g.shape
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink > 0
    sk = skeletonize(ink)
    n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    length = np.bincount(lab[sk], minlength=n).astype(float)
    area = np.bincount(lab.ravel(), minlength=n).astype(float)
    length = np.maximum(length, np.sqrt(area))                         # a blob without a skeleton still has a size
    plane = np.ones(n)
    if depth is not None:
        d = cv2.resize(depth, (W, H), interpolation=cv2.INTER_AREA).astype(float)
        d = (d - np.percentile(d, 2)) / max(1.0, np.percentile(d, 98) - np.percentile(d, 2))
        plane = np.bincount(lab.ravel(), weights=np.clip(d, 0, 1).ravel(), minlength=n) / np.maximum(area, 1)
        plane = FAR_WEIGHT + (1 - FAR_WEIGHT) * plane
    weight = length * plane
    weight[0] = -1                                                      # the paper
    order = np.argsort(-weight)[: n - 1]
    cost = TIME_PER_MARK_S + TIME_PER_WIDTH_S * length[order] / W
    keep = order[np.cumsum(cost) <= minutes * 60]
    k = len(keep)
    thick, thin = keep[: int(k * THICK_SHARE)], keep[int(k * (1 - THIN_SHARE)):]
    mid = keep[int(k * THICK_SHARE): int(k * (1 - THIN_SHARE))]
    out = np.isin(lab, mid) & ink
    out |= cv2.dilate((np.isin(lab, thick) & ink).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    out |= np.isin(lab, thin) & sk
    cv2.imwrite(dst, np.where(out, 0, 255).astype(np.uint8))
    est = float((TIME_PER_MARK_S + TIME_PER_WIDTH_S * length[keep] / W).sum()) / 60
    print(f"poenostavi: {n - 1} strokes -> {k} (budget {minutes:g} min, about {est:.0f} min; "
          f"thick {len(thick)}, as drawn {len(mid)}, thin {len(thin)}) -> {dst}")
    return dst, n - 1, k, est


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        sys.exit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else os.path.splitext(src)[0] + "_poenostavljena.png"
    foto = arg("--foto", None)
    simplify(src, dst, float(arg("--min", 12)), depth_of(foto) if foto else None)


if __name__ == "__main__":
    main()
