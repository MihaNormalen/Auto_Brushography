"""poteze_iz_foto.py - a photo becomes BRUSH MARKS AT THE BRUSH'S OWN SIZE (2026-12-08), without ComfyUI.

    python poteze_iz_foto.py photo.jpg out.png [--w 100] [--h 110] [--brush 1.1] [--wide 2.5]

The general rule (from the first mini portrait, 12-07: a pen drawing scaled down to a 100 mm sheet lost the face, its lines
were 5-10x thinner than the brush): the picture is made at the scale of the paper and of the brush, so every mark can be
painted as it is.
  - the size: 1 px = 0.25 mm of paper (--w x --h mm); a mark is between the brush's thinnest (--brush) and widest (--wide)
  - the DIRECTION of a mark follows the form: along the edges and tonal changes of the photo (structure tensor, smoothed)
  - the DARKNESS sets how many marks and how wide: dark = wide marks close together, light = few thin ones, white = paper
  - the FORM keeps its drawing: the strongest edges (eyes, mouth, contour) as thin lines, put down first
  - marks never touch each other (a gap of half a brush): each is one stroke for paint.py, never a merged blob
  - DSINE + DEPTH (2026-12-08, user: "don't forget DSINE and all the tools"): when ComfyUI is reachable (or the maps are
    already in ko/comfy/<name>_volumen/), the direction is turned ROUND THE FORM by the surface normals (DSINE: across the
    turn of the cheek, the shoulder), and the depth (Depth Anything) quietens the far planes (fewer, thinner marks). Without
    them the photo's own structure gives the direction - the tool works without ComfyUI too
  - FOCUS: when there is a face, the picture is framed on head and shoulders, and the drawing (edges) is kept near the
    face and thinned out towards the edges of the picture (the background stays quiet)."""
import sys

import cv2
import numpy as np

PX_MM = 4.0


def arg(name, default):
    a = sys.argv
    return type(default)(a[a.index(name) + 1]) if name in a else default


def direction(g):
    """the angle ALONG the form at every pixel (radians), from the smoothed structure tensor."""
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    s = 6.0 * PX_MM
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), s)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), s)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    return 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2       # across the gradient = along the edge


def trace(x, y, ang, step, n, h, w):
    """a streamline from (x, y) along the field, both ways, n steps each."""
    halves = []
    for sgn in (1, -1):
        px, py, prev, half = x, y, None, []
        for _ in range(n):
            a = ang[int(py), int(px)]
            dx, dy = np.cos(a), np.sin(a)
            if prev is not None and dx * prev[0] + dy * prev[1] < 0:
                dx, dy = -dx, -dy
            prev = (dx, dy)
            px, py = px + sgn * dx * step, py + sgn * dy * step
            if not (1 <= px < w - 1 and 1 <= py < h - 1):
                break
            half.append((px, py))
        halves.append(half)
    return halves[1][::-1] + [(x, y)] + halves[0]


def maps(photo):
    """(normals, depth) of the photo from ComfyUI (DSINE, Depth Anything V2), cached in ko/comfy/<name>_volumen/; None, None
    when ComfyUI is not reachable and nothing is cached."""
    import os
    name = os.path.splitext(os.path.basename(photo))[0]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ko", "comfy", name + "_volumen")
    files = {"normale.png": "DSINE-NormalMapPreprocessor", "globina.png": "DepthAnythingV2Preprocessor"}
    if not all(os.path.isfile(os.path.join(out, f)) for f in files):
        try:
            import socket
            import urllib.parse
            import settings as S
            u = urllib.parse.urlparse(S.COMFY_URL)
            socket.create_connection((u.hostname, u.port or 80), 3).close()
            import comfy_client as CC
            os.makedirs(out, exist_ok=True)
            for f, node in files.items():
                w = {"1": {"class_type": "LoadImage", "inputs": {"image": "x"}},
                     "2": {"class_type": node, "inputs": {"image": ["1", 0], "resolution": 768}},
                     "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": f[:-4]}}}
                if node.startswith("Depth"):
                    w["2"]["inputs"]["ckpt_name"] = "depth_anything_v2_vitl.pth"
                CC.run(w, photo, os.path.join(out, f), wait_s=600)
            print(f"DSINE normals + depth from ComfyUI: {out}")
        except Exception as e:
            print(f"no DSINE / depth (ComfyUI not reachable: {e}) - the photo's own structure gives the direction")
            return None, None
    return cv2.imread(os.path.join(out, "normale.png")), cv2.imread(os.path.join(out, "globina.png"), 0)


def round_the_form(a, n, k=0.35):
    """the direction turned round the form where the surface turns (as flow_field.with_volume): across the slope."""
    n = n[..., ::-1].astype(np.float32) / 127.5 - 1.0
    nx, ny = n[..., 0], -n[..., 1]
    th = np.arctan2(ny, nx) + np.pi / 2
    w = np.clip(2.0 * np.hypot(nx, ny), 0.0, 1.0) * k
    c = (1 - w) * np.cos(2 * a) + w * np.cos(2 * th)
    s_ = (1 - w) * np.sin(2 * a) + w * np.sin(2 * th)
    return 0.5 * np.arctan2(s_, c)


def face_frame(img, aspect):
    """the biggest face -> a head-and-shoulders crop of the given aspect (w/h), and the face centre in the crop; else None."""
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    W0 = g.shape[1]
    f = []
    for name, flip in (("haarcascade_frontalface_default.xml", False), ("haarcascade_profileface.xml", False),
                       ("haarcascade_profileface.xml", True)):                 # from the front, then in profile both ways
        cc = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        r = cc.detectMultiScale(cv2.flip(g, 1) if flip else g, 1.1, 5, minSize=(W0 // 12,) * 2)
        f = [(W0 - x - w, y, w, h) for x, y, w, h in r] if flip else list(r)
        if len(f):
            break
    if len(f) == 0:
        return img, None, (0, 0, img.shape[1], img.shape[0])
    x, y, w, h = max(f, key=lambda r: r[2] * r[3])
    ch = min(img.shape[0], int(h * 3.0))
    cw = min(img.shape[1], int(ch * aspect))
    ch = min(ch, int(cw / aspect))
    cx, cy = x + w / 2, y + h * 0.5
    x0 = int(np.clip(cx - cw / 2, 0, img.shape[1] - cw))
    y0 = int(np.clip(cy - ch * 0.38, 0, img.shape[0] - ch))          # the eyes a bit above the middle
    return img[y0:y0 + ch, x0:x0 + cw], (cx - x0, cy - y0, w), (x0, y0, cw, ch)


def make(src, dst, w_mm=100.0, h_mm=110.0, brush=1.1, wide=2.5, seed=1):
    rng = np.random.default_rng(seed)
    photo = cv2.imread(src)
    img, face, (bx, by, bw, bh) = face_frame(photo, w_mm / h_mm)
    nrm, dep = maps(src)
    W, H = int(w_mm * PX_MM), int(h_mm * PX_MM)
    s = min(W / img.shape[1], H / img.shape[0])
    if face:
        face = (face[0] * s, face[1] * s, face[2] * s)
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    g = cv2.GaussianBlur(g, (0, 0), 0.6 * PX_MM).astype(np.float32) / 255.0
    dark = np.clip((0.85 - g) / 0.7, 0, 1)                              # 0 = paper white, 1 = the darkest
    ang = direction(g * 255)
    def crop(m):                                                        # a map of the whole photo -> this picture
        m = cv2.resize(m, (photo.shape[1], photo.shape[0]))
        return cv2.resize(m[by:by + bh, bx:bx + bw], (W, H), interpolation=cv2.INTER_AREA)
    if nrm is not None:
        ang = round_the_form(ang, crop(nrm))
    plane = np.ones((H, W), np.float32) if dep is None else 0.4 + 0.6 * crop(dep).astype(np.float32) / 255.0   # near 1, far 0.4
    out = np.full((H, W), 255, np.uint8)
    taken = np.zeros((H, W), np.uint8)                                  # ink + half a brush around it: no mark may touch
    gap = int(round(0.5 * brush * PX_MM))
    # focus: 1 at the face, falling to 0.25 two face-widths away (no face: 1 everywhere)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if face:
        focus = np.clip(1.0 - 0.75 * (np.hypot(xx - face[0], yy - face[1]) / (2.0 * face[2])), 0.25, 1.0)
    elif dep is not None:                                               # no face: the NEAREST plane is the subject
        focus = np.clip((plane - 0.4) / 0.6, 0.25, 1.0) ** 0.7
    else:
        focus = np.ones((H, W), np.float32)
    # 1. the drawing: the edges, thin; near the face the weaker ones too, far away only the strongest
    gg = (g * 255).astype(np.uint8)
    near = (plane > 0.6).astype(np.uint8) * 255                        # the far planes (depth) keep no drawing: a quiet background
    e = cv2.Canny(gg, 25, 70) & (focus > 0.8).astype(np.uint8) * 255 | cv2.Canny(gg, 60, 160) & (focus > 0.4).astype(np.uint8) * 255 & near
    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    t = max(1, int(round(brush * PX_MM)))
    for c in sorted(cnts, key=len, reverse=True):
        if len(c) < 4 * PX_MM:
            continue
        m = np.zeros_like(out)
        cv2.polylines(m, [c], False, 255, t)
        if (taken[m > 0] > 0).mean() > 0.3:
            continue
        out[m > 0] = 0
        taken |= cv2.dilate(m, np.ones((2 * gap + 1,) * 2, np.uint8))
    # 2. the tone: marks along the form, darker = wider and closer
    cell = int(wide * PX_MM * 1.6)
    ys, xs = np.mgrid[cell // 2:H:cell // 2, cell // 2:W:cell // 2]
    order = rng.permutation(xs.size)
    for i in order:
        x = float(xs.flat[i] + rng.uniform(-cell / 3, cell / 3))
        y = float(ys.flat[i] + rng.uniform(-cell / 3, cell / 3))
        if not (1 <= x < W - 1 and 1 <= y < H - 1):
            continue
        d = dark[int(y), int(x)]
        if d < 0.15 or rng.random() > d * 1.2 * (0.5 + 0.5 * focus[int(y), int(x)]) * plane[int(y), int(x)]:
            continue
        width = brush + (wide - brush) * d
        length = (4.0 + 6.0 * rng.random()) * PX_MM
        pts = trace(x, y, ang, 1.0, int(length / 2), H, W)
        m = np.zeros_like(out)
        cv2.polylines(m, [np.int32(pts).reshape(-1, 1, 2)], False, 255, max(1, int(round(width * PX_MM))))
        if taken[m > 0].any():
            continue
        out[m > 0] = 0
        taken |= cv2.dilate(m, np.ones((2 * gap + 1,) * 2, np.uint8))
    cv2.imwrite(dst, out)
    n = cv2.connectedComponents(255 - out)[0] - 1
    print(f"{dst}: {W}x{H} px = {W / PX_MM:.0f} x {H / PX_MM:.0f} mm, {n} marks, ink {100 * (out == 0).mean():.0f} %")
    return dst


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2], arg("--w", 100.0), arg("--h", 110.0), arg("--brush", 1.1), arg("--wide", 2.5))
