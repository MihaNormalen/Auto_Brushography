"""color_shapes.py - PARTS, SHAPES AND THE KEY OF A PART for colour painting (2026-11-24; PDF "Deli, oblike in meje",
theory 3rd ed. ch. 10-14).

A pass chosen spot by spot has no shape: its mask knows where a paint was best at that moment, not where the shirt is -
blobs. This module gives the program an idea of the picture (Butina's lik, the gestalt):

  PARTS   what ComfyUI's segmentation (OneFormer, ADE20K) calls one thing - sky, hills, fence, plants, the person - with the
          FACE as a part of its own (a face detector inside the person). Small bits join their neighbour.
  SHAPES  inside every part a colour separation (k-means in Lab, a little by position): hair, face, arms, shirt, trousers.
          Their borders are FIXED BORDERS.
  SNAP    every pass is compared with the shapes: a shape the pass wants for the most part (COLOR_SNAP_FULL) it gets whole,
          a shape it barely touches (COLOR_SNAP_NONE) it does not get, in between only the wanted part - never across.
  KEY     every part has its key: its median lightness and colour. When a part has drifted from its key on the sheet
          (COLOR_KEY_DRIFT), a pass over the WHOLE part is offered first (color_paint.choose) - one glaze over the face,
          then the spots.
  FACE    the head cropped and enlarged 4x on ComfyUI: TEED lines and the MediaPipe face mesh (eyes, irises, mouth); the
          lines go into the finish's line map, the irises as dabs (color_lines.line_map).

    python color_shapes.py make ko/picture.jpg      # parts + shapes -> ko/cp_shapes.npz, ko/cp_shapes_view.png
Without ComfyUI the parts come from the depth planes (color_planes) or one part for the whole picture; nothing stops.
"""
import json
import os
import sys
import time
import urllib.parse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import settings as S

DIR = os.path.join(HERE, "ko")
CACHE = os.path.join(DIR, "comfy")
SHAPES = os.path.join(DIR, "cp_shapes.npz")


def setting(name, default):
    return getattr(S, name, default)


def _name(image):
    return os.path.splitext(os.path.basename(image))[0]


def _comfy(image_path, nodes, outs, wait_s=600):
    """Run a small ComfyUI graph on one picture: nodes = {id: (class, inputs)} with "IMG" for the loaded picture;
    outs = {node id: file to save}. True when all were saved."""
    import comfy_client as C
    url = setting("COMFY_URL", None)
    if url:
        C.URL = str(url).rstrip("/")
    name = C.upload(image_path)
    wf = {"1": {"class_type": "LoadImage", "inputs": {"image": name}}}
    for k, (cls, inp) in nodes.items():
        wf[k] = {"class_type": cls, "inputs": {a: (["1", 0] if v == "IMG" else v) for a, v in inp.items()}}
    for k in outs:
        wf["s" + k] = {"class_type": "SaveImage", "inputs": {"images": [k, 0], "filename_prefix": "brush_shapes"}}
    pid = json.loads(C._post("/prompt", json.dumps({"prompt": wf}).encode()))["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            h = json.loads(C._get(f"/history/{pid}", timeout=30))
        except OSError:
            time.sleep(3)
            continue
        st = h.get(pid, {}).get("status", {})
        if st.get("status_str") == "error":
            raise RuntimeError(json.dumps(st)[:300])
        if st.get("completed"):
            for k, path in outs.items():
                im = h[pid]["outputs"]["s" + k]["images"][0]
                q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                            "type": im.get("type", "output")})
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(C._get(f"/view?{q}", timeout=120))
            return True
        time.sleep(2)
    raise RuntimeError(f"nothing after {wait_s} s")


# ------------------------------------------------------------------------------------------------------------- parts
def segmentation(image):
    """ADE20K segmentation colours of the picture (its own size, BGR), made once on ComfyUI (ko/comfy/<name>_ade_seg.png)."""
    img = cv2.imread(image)
    h, w = img.shape[:2]
    p = os.path.join(CACHE, _name(image) + "_ade_seg.png")
    if not (os.path.isfile(p) and os.path.getmtime(p) >= os.path.getmtime(image)):
        try:
            print(f"color_shapes: the picture's parts (OneFormer ADE20K) on ComfyUI ...", flush=True)
            _comfy(image, {"2": ("OneFormer-ADE20K-SemSegPreprocessor", {"image": "IMG", "resolution": 1024})}, {"2": p})
        except Exception as e:
            print(f"color_shapes: no segmentation ({e})")
            return None
    s = cv2.imread(p)
    return None if s is None else cv2.resize(s, (w, h), interpolation=cv2.INTER_NEAREST)


def face_box(image):
    """The largest face (x, y, w, h) in the picture, or None (OpenCV's face detector)."""
    img = cv2.imread(image)
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    m = max(60, min(img.shape[:2]) // 25)
    f = cas.detectMultiScale(g, 1.1, 5, minSize=(m, m))
    return None if len(f) == 0 else tuple(int(v) for v in max(f, key=lambda q: q[2] * q[3]))


def parts_of(image):
    """Part number per pixel of the picture (int32, its own size), names {id: str}. The face is a part of its own."""
    img = cv2.imread(image)
    h, w = img.shape[:2]
    seg = segmentation(image)
    if seg is None:
        P = np.zeros((h, w), np.int32)
        names = {0: "picture"}
    else:
        cols, inv = np.unique(seg.reshape(-1, 3), axis=0, return_inverse=True)
        P = inv.reshape(h, w).astype(np.int32)
        names = {k: f"part{k}" for k in range(len(cols))}
        # small parts (under COLOR_PART_MIN_SHARE) join the part they touch most
        mn = float(setting("COLOR_PART_MIN_SHARE", 0.01))
        for k in np.argsort(np.bincount(P.ravel(), minlength=len(cols))):
            m = P == k
            if not m.any() or m.mean() >= mn:
                continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            ring &= ~m
            if ring.any():
                P[m] = np.bincount(P[ring]).argmax()
    fb = face_box(image) if bool(setting("COLOR_FACE_PART", True)) else None
    if fb is not None:
        x, y, fw, fh = fb
        face = np.zeros((h, w), np.uint8)
        cv2.ellipse(face, (int(x + fw / 2), int(y + fh * 0.55)), (int(fw * 0.36), int(fh * 0.5)), 0, 0, 360, 1, -1)
        under = np.bincount(P[face > 0]).argmax()                       # the part the face sits in (the person)
        fid = int(P.max()) + 1
        P[(face > 0) & (P == under)] = fid
        names[fid] = "face"
    ids = np.unique(P)                                                  # renumber 0..n-1
    remap = np.zeros(int(P.max()) + 1, np.int32)
    remap[ids] = np.arange(len(ids))
    return remap[P], {int(remap[k]): v for k, v in names.items() if k in set(ids.tolist())}


# ------------------------------------------------------------------------------------------------------------ shapes
def shapes_in(img, P, names):
    """Shape number per pixel: inside every part a k-means of its colours (Lab + a little position), k by its size."""
    h, w = P.shape
    lab = cv2.cvtColor(cv2.bilateralFilter(img, 9, 30, 9), cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pos_w = float(setting("COLOR_SHAPE_POS_WEIGHT", 0.04)) * 1000.0 / max(h, w)
    Sh = np.zeros((h, w), np.int32)
    nxt = 0
    per = float(setting("COLOR_SHAPES_PER_SHARE", 40.0))
    for k in np.unique(P):
        m = P == k
        share = float(m.mean())
        kk = int(np.clip(round(share * per), 2, int(setting("COLOR_SHAPES_MAX_PER_PART", 8))))
        if names.get(int(k)) == "face":
            kk = int(setting("COLOR_FACE_SHAPES", 5))
        X = np.c_[lab[m], pos_w * xx[m], pos_w * yy[m]].astype(np.float32)
        if len(X) < kk * 20:
            Sh[m] = nxt; nxt += 1
            continue
        sub = X[np.random.default_rng(1).choice(len(X), min(len(X), 40000), replace=False)]
        _, _, cen = cv2.kmeans(sub, kk, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        d = ((X[:, None, :] - cen[None]) ** 2).sum(-1)
        lab_k = d.argmin(1)
        tmp = np.full((h, w), -1, np.int32); tmp[m] = lab_k
        tmp = cv2.medianBlur(np.where(m, tmp + 1, 0).astype(np.uint8), 5).astype(np.int32) - 1
        tmp[~m] = -1
        for j in range(kk):
            sel = m & (tmp == j)
            n, cc, st, _ = cv2.connectedComponentsWithStats(sel.astype(np.uint8), connectivity=8)
            for c in range(1, n):
                Sh[cc == c] = nxt; nxt += 1
        left = m & (tmp < 0)
        if left.any():
            Sh[left] = nxt; nxt += 1
    # small shapes (under COLOR_SHAPE_MIN_SHARE of the picture) join the shape of their part they touch most
    mn = float(setting("COLOR_SHAPE_MIN_SHARE", 0.0008)) * h * w
    cnt = np.bincount(Sh.ravel())
    for s in np.argsort(cnt):
        if cnt[s] == 0 or cnt[s] >= mn:
            continue
        m = Sh == s
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~m & (P == P[m][0])
        if ring.any():
            t = np.bincount(Sh[ring]).argmax()
            Sh[m] = t; cnt[t] += cnt[s]; cnt[s] = 0
    ids = np.unique(Sh)
    remap = np.zeros(int(Sh.max()) + 1, np.int32); remap[ids] = np.arange(len(ids))
    return remap[Sh]


def make(image, shape_hw):
    """Parts and shapes of the picture on the work grid (shape_hw) -> ko/cp_shapes.npz (+ a view). Returns (parts, shapes, names)."""
    img = cv2.imread(image)
    P, names = parts_of(image)
    Sh = shapes_in(img, P, names)
    H, W = shape_hw
    Pg = cv2.resize(P.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    Sg = cv2.resize(Sh.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    np.savez_compressed(SHAPES, parts=Pg, shapes=Sg, image=os.path.abspath(image), names=json.dumps(names))
    view(img, P, Sh, os.path.join(DIR, "cp_shapes_view.png"))
    print(f"color_shapes: {len(names)} parts ({', '.join(sorted(set(names.values())))}), {int(Sh.max()) + 1} shapes "
          f"-> {os.path.relpath(SHAPES, HERE)}")
    return Pg, Sg, names


def load(shape_hw, image=None):
    """(parts, shapes, names) on the work grid, or (None, None, {}) when there is none for this picture."""
    if not os.path.isfile(SHAPES):
        return None, None, {}
    z = np.load(SHAPES, allow_pickle=False)
    if image is not None and os.path.normcase(str(z["image"])) != os.path.normcase(os.path.abspath(image)):
        return None, None, {}
    P, Sh = z["parts"], z["shapes"]
    if P.shape != tuple(shape_hw):
        H, W = shape_hw
        P = cv2.resize(P.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        Sh = cv2.resize(Sh.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return P, Sh, {int(k): v for k, v in json.loads(str(z["names"])).items()}


def view(img, P, Sh, out):
    """The picture | every shape in its mean colour with its borders (parts' borders darker)."""
    col = np.zeros_like(img)
    for s in np.unique(Sh):
        m = Sh == s
        col[m] = img[m].mean(0)
    eS = cv2.morphologyEx(Sh.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    eP = cv2.morphologyEx(P.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    col[eS] = (150, 150, 150); col[eP] = (40, 40, 40)
    cv2.imwrite(out, np.hstack([img, col]))


# -------------------------------------------------------------------------------------------------------------- snap
def snap(m, Sh):
    """A pass's mask snapped to the shapes: a shape it wants for COLOR_SNAP_FULL or more it gets whole, under COLOR_SNAP_NONE
    not at all, in between only the wanted part (inside the shape - never across its border)."""
    if Sh is None or Sh.shape != m.shape:
        return m
    full, none = float(setting("COLOR_SNAP_FULL", 0.6)), float(setting("COLOR_SNAP_NONE", 0.15))
    n = int(Sh.max()) + 1
    tot = np.bincount(Sh.ravel(), minlength=n).astype(np.float64)
    hit = np.bincount(Sh.ravel(), weights=m.ravel().astype(np.float64), minlength=n)
    share = hit / np.maximum(tot, 1)
    out = m.copy()
    out |= (share >= full)[Sh]
    out &= ~((share < none)[Sh])
    return out


# --------------------------------------------------------------------------------------------------------------- key
def drifted(now_lab, target_lab, P, names, min_share=None, limit=None):
    """The parts whose key (median Lab) on the sheet is more than COLOR_KEY_DRIFT from the picture's: [(part, dE, mask)]."""
    if P is None:
        return []
    limit = float(setting("COLOR_KEY_DRIFT", 6.0)) if limit is None else limit
    min_share = float(setting("COLOR_KEY_MIN_SHARE", 0.01)) if min_share is None else min_share
    out = []
    for k in np.unique(P):
        m = P == k
        if m.mean() < min_share and names.get(int(k)) != "face":
            continue
        d = float(np.linalg.norm(np.median(now_lab[m], axis=0) - np.median(target_lab[m], axis=0)))
        if d > limit:
            out.append((int(k), d, m))
    return sorted(out, key=lambda t: -t[1])


# -------------------------------------------------------------------------------------------------------------- face
def face_lines(image, out_shape):
    """The face's own drawing: the head cropped, enlarged 4x, TEED + MediaPipe face mesh on ComfyUI (cached in ko/comfy/),
    back at the picture's size: (lines 0/1 float32, irises [(x, y, r_px)]), or (None, []) without a face / ComfyUI."""
    fb = face_box(image)
    if fb is None:
        return None, []
    img = cv2.imread(image)
    H, W = img.shape[:2]
    x, y, w, h = fb
    cx, cy, half = x + w / 2, y + h * 0.45, int(0.95 * max(w, h))
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half * 1.05))
    x1, y1 = int(min(W, cx + half)), int(min(H, cy + half * 0.95))
    name = _name(image)
    big_p = os.path.join(CACHE, name + "_head4x.png")
    tp, mp = os.path.join(CACHE, name + "_head_teed.png"), os.path.join(CACHE, name + "_head_mesh.png")
    if not (os.path.isfile(tp) and os.path.isfile(mp) and os.path.getmtime(tp) >= os.path.getmtime(image)):
        big = cv2.resize(img[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        os.makedirs(CACHE, exist_ok=True); cv2.imwrite(big_p, big)
        R = max(64, max(big.shape[:2]) // 64 * 64)
        try:
            print("color_shapes: the face, enlarged 4x: TEED and the face mesh on ComfyUI ...", flush=True)
            _comfy(big_p, {"2": ("TEEDPreprocessor", {"image": "IMG", "resolution": R}),
                           "3": ("MediaPipe-FaceMeshPreprocessor", {"image": "IMG", "resolution": R, "max_faces": 1, "min_confidence": 0.3})},
                   {"2": tp, "3": mp})
        except Exception as e:
            print(f"color_shapes: no face drawing ({e})")
            return None, []
    cw, ch = x1 - x0, y1 - y0
    t = cv2.resize(cv2.imread(tp, 0), (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lines = np.zeros((H, W), np.float32)
    face = np.zeros((H, W), np.uint8)
    cv2.ellipse(face, (int(x + w / 2), int(y + h * 0.55)), (int(w * 0.42), int(h * 0.58)), 0, 0, 360, 1, -1)
    lines[y0:y1, x0:x1] = (t > float(setting("COLOR_FACE_TEED_MIN", 0.35))).astype(np.float32)
    lines *= face                                                         # inside the face (the hair keeps the coarse lines)
    irises = []
    mesh = cv2.imread(mp)
    if mesh is not None and bool(setting("COLOR_FACE_IRIS_DABS", True)):
        mesh = cv2.resize(mesh, (cw * 4, ch * 4), interpolation=cv2.INTER_NEAREST)
        mb = (mesh.max(-1) > 40).astype(np.uint8)
        cnts, _ = cv2.findContours(cv2.dilate(mb, np.ones((5, 5), np.uint8)), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if cnts:
            oval = max(cnts, key=cv2.contourArea)
            ox, oy, ow, oh = cv2.boundingRect(oval)
            for c in cnts:
                bx, by, bw, bh = cv2.boundingRect(c)
                ry = (by + bh / 2 - oy) / max(oh, 1)
                if c is oval or bw > 0.15 * ow or ry > 0.5 or cv2.contourArea(c) < 10:
                    continue
                circ = 4 * np.pi * cv2.contourArea(c) / max(cv2.arcLength(c, True) ** 2, 1)
                if circ > 0.3:                                            # a small round ring in the eye row: an iris
                    (ex, ey), _ = cv2.minEnclosingCircle(c)
                    irises.append((x0 + ex / 4.0, y0 + ey / 4.0))
    merged = []                                                       # one iris found twice (its inner and outer ring): once
    for px, py in irises:
        if all(np.hypot(px - qx, py - qy) > 0.08 * w for qx, qy in merged):
            merged.append((px, py))
    return lines, merged


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "make":
        im = sys.argv[2]
        h, w = cv2.imread(im).shape[:2]
        make(im, (h // 2, w // 2))
    else:
        raise SystemExit(__doc__)
