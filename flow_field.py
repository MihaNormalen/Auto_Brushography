"""flow_field.py - THE DIRECTION OF THE FORM at every point of a picture (2026-11-29, the user: 'strokes must follow the form,
also the big corrections; the raster does not hold the form'). Tested in the lab note of 29.11 (chapter 9): version 3.

Sources (each with its own confidence, blended in doubled-angle space - a direction and its reverse are the same line):
  1. the edges of the DRAWING (TEED, ko/comfy/<name>_teed.png): along the real edges, spread into the flat inside;
     where no edge is near, far planes (depth) lie down (horizontal);
  2. the BODY (MediaPipe pose, ko/comfy/<name>_pose.npy + parts ko/comfy/<name>_mp_parts.npy): along the limbs, ACROSS the
     torso (wrapping it), across the face with a slight bend; the hair keeps the drawing's flow;
  3. the user's OWN line model (Poteza2 drawings, ko/comfy/<name>_poteza2_*.png): the thin hatching lines lead in the figure
     where they are dense and agree;
  4. DEPTH (Depth Anything, ko/comfy/<name>_depth.png): along the iso-depth lines (contour lines wrap belly, knees, slopes);
     the depth JUMPS (outlines) are left out - they would give the concentric outline raster again.
Every source is optional: what is missing is skipped.

    python flow_field.py ko/mati_mahnic.jpg      # computes and caches ko/comfy/mati_mahnic_flow.npy (+ a picture of it)
Use: flow_field.get(picture) -> angle array (radians, image coordinates: x right, y DOWN), the picture's own size."""
import os
import sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
COMFY = os.path.join(HERE, "ko", "comfy")
sys.path.insert(0, HERE)
try:
    import settings as S
except Exception:
    S = None


def _set(name, default):
    return getattr(S, name, default) if S is not None else default


def _read_gray(path, W, H):
    if not os.path.isfile(path):
        return None
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3:
        im = im.mean(2)
    im = im.astype(np.float32)
    im /= max(float(im.max()), 1e-6)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def _blend(a_base, a_new, k):
    vx = (1 - k) * np.cos(2 * a_base) + k * np.cos(2 * a_new)
    vy = (1 - k) * np.sin(2 * a_base) + k * np.sin(2 * a_new)
    return 0.5 * np.arctan2(vy, vx)


def compute(picture, work_side=600, verbose=True):
    """The flow angle (radians, image coordinates) at the picture's own size, and a dict of what each source contributed."""
    name = os.path.splitext(os.path.basename(picture))[0]
    img0 = cv2.imread(picture)
    H0, W0 = img0.shape[:2]
    s = work_side / max(H0, W0)
    W, H = int(round(W0 * s)), int(round(H0 * s))
    img = cv2.resize(img0, (W, H), interpolation=cv2.INTER_AREA)
    info = {}
    # ---- 1. edges of the drawing ----
    teed = _read_gray(os.path.join(COMFY, f"{name}_teed.png"), W, H)
    depth = _read_gray(os.path.join(COMFY, f"{name}_depth.png"), W, H)
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    t_ang = np.arctan2(gy, gx) + np.pi / 2
    if teed is not None:
        w = np.clip(teed - 0.15, 0, None) ** 1.5
        info["teed"] = True
    else:                                                    # no drawing: the strongest gradients stand in for it
        gm = np.hypot(gx, gy)
        w = np.clip(gm / (np.percentile(gm, 97) + 1e-6) - 0.3, 0, 1) ** 1.5
        info["teed"] = False
    c2, s2 = w * np.cos(2 * t_ang), w * np.sin(2 * t_ang)
    sp = lambda a, sg: cv2.GaussianBlur(a, (0, 0), sg * s * 600 / 600)
    C = sp(c2, 6) + 0.25 * sp(c2, 24)
    S2 = sp(s2, 6) + 0.25 * sp(s2, 24)
    strength = np.sqrt(C ** 2 + S2 ** 2)
    strength /= np.percentile(strength, 95) + 1e-6
    ang = 0.5 * np.arctan2(S2, C)
    if depth is not None:                                    # weak field on a far plane: lie down (horizontal)
        weak = np.clip(1 - 1.5 * strength, 0, 1) * (depth < float(_set("FLOW_FAR_DEPTH", 0.35)))
        vx, vy = np.cos(ang) * (1 - weak) + weak, np.sin(ang) * (1 - weak)
        ang = np.arctan2(vy, vx)
    # ---- 2. the body ----
    parts_p = os.path.join(COMFY, f"{name}_mp_parts.npy")
    pose_p = os.path.join(COMFY, f"{name}_pose.npy")
    person = np.zeros((H, W), bool)
    if os.path.isfile(parts_p) and os.path.isfile(pose_p):
        mp = cv2.resize(np.load(parts_p).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        person = (mp > 0) & (mp != 5)
        P = np.load(pose_p)[:, :2].astype(np.float32)
        ph, pw = np.load(parts_p).shape
        P[:, 0] *= W / pw
        P[:, 1] *= H / ph
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        best_d = np.full((H, W), 1e9, np.float32)
        body = np.zeros((H, W), np.float32)
        for a, b in [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28), (15, 19), (16, 20)]:
            A, B = P[a], P[b]
            AB = B - A
            L2 = float(AB @ AB) + 1e-6
            t = np.clip(((xx - A[0]) * AB[0] + (yy - A[1]) * AB[1]) / L2, 0, 1)
            d = np.hypot(xx - (A[0] + t * AB[0]), yy - (A[1] + t * AB[1]))
            m = d < best_d
            best_d[m] = d[m]
            body[m] = np.arctan2(AB[1], AB[0])
        sh_c, hip_c = (P[11] + P[12]) / 2, (P[23] + P[24]) / 2
        spine = hip_c - sh_c
        tx = ((xx - sh_c[0]) * spine[0] + (yy - sh_c[1]) * spine[1]) / float(spine @ spine)
        lat = np.abs((xx - sh_c[0]) * spine[1] - (yy - sh_c[1]) * spine[0]) / float(np.linalg.norm(spine))
        torso = (tx > -0.05) & (tx < 1.15) & (lat < np.linalg.norm(P[11] - P[12]) / 2 * 1.05)
        body[torso] = np.arctan2(spine[1], spine[0]) + np.pi / 2
        face = mp == 3
        up = P[0] - sh_c
        rel = ((xx - P[0][0]) * up[1] - (yy - P[0][1]) * up[0]) / float(np.linalg.norm(up))
        hw = 0.55 * float(np.linalg.norm(P[7] - P[8])) + 1e-3
        body[face] = (np.arctan2(up[1], up[0]) + np.pi / 2 + 0.6 * np.clip(rel / hw, -1, 1) * np.sign(-up[1]))[face]
        ang = np.where(person & (mp != 1), body, ang)
        info["pose"] = True
    # ---- 3. the user's line model ----
    pot = sorted(f for f in os.listdir(COMFY) if f.startswith(f"{name}_poteza2_") and f.endswith(".png")) if os.path.isdir(COMFY) else []
    if pot and person.any():
        Cl = Sl = Wl = 0
        for f in pot:
            gg = _read_gray(os.path.join(COMFY, f), W, H)
            ink = np.clip(0.85 - gg, 0, None)
            thin = np.clip(ink - cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), 0, None)
            lx, ly = cv2.Sobel(thin, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(thin, cv2.CV_32F, 0, 1, ksize=3)
            jxx, jyy, jxy = (cv2.GaussianBlur(q, (0, 0), 2.0) for q in (lx * lx, ly * ly, lx * ly))
            a_ = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
            mg = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
            Cl = Cl + cv2.GaussianBlur(mg * np.cos(2 * a_), (0, 0), 7)
            Sl = Sl + cv2.GaussianBlur(mg * np.sin(2 * a_), (0, 0), 7)
            Wl = Wl + cv2.GaussianBlur(mg, (0, 0), 7)
        coh = np.sqrt(Cl ** 2 + Sl ** 2) / (Wl + 1e-6)
        st = np.sqrt(Cl ** 2 + Sl ** 2)
        st /= np.percentile(st[person], 90) + 1e-6
        k = np.clip((np.clip(st, 0, 1) * coh - 0.15) / 0.35, 0, 1)
        a_line = 0.5 * np.arctan2(Sl, Cl)
        ang = np.where(person, _blend(ang, a_line, k), ang)
        info["poteza2"] = len(pot)
        k_pot = k
    else:
        k_pot = np.zeros((H, W), np.float32)
    # ---- 4. depth: contour lines ----
    if depth is not None:
        ds = cv2.GaussianBlur(depth, (0, 0), 4.0)
        dx, dy = cv2.Sobel(ds, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(ds, cv2.CV_32F, 0, 1, ksize=5)
        gm = np.hypot(dx, dy)
        iso = np.arctan2(dy, dx) + np.pi / 2
        d1 = cv2.GaussianBlur(depth, (0, 0), 1.2)
        raw = np.hypot(cv2.Sobel(d1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(d1, cv2.CV_32F, 0, 1, ksize=3))
        jump = cv2.dilate((raw > np.percentile(raw, 93)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        lo, hi = np.percentile(gm, 35), np.percentile(gm, 92)
        wd = np.clip((gm - lo) / (hi - lo + 1e-6), 0, 1) * (~jump)
        Cd, Sd, Wd = (cv2.GaussianBlur(q, (0, 0), 5) for q in (wd * np.cos(2 * iso), wd * np.sin(2 * iso), wd))
        coh_d = np.sqrt(Cd ** 2 + Sd ** 2) / (Wd + 1e-6)
        bw = cv2.GaussianBlur(wd, (0, 0), 5)
        k_d = np.clip(bw / (np.percentile(bw[~jump], 60) + 1e-6), 0, 1) * np.clip((coh_d - 0.3) / 0.5, 0, 1)
        a_depth = 0.5 * np.arctan2(Sd, Cd)
        kk = np.where(person, 0.85 * k_d * (1 - 0.6 * k_pot), 0.6 * k_d)
        ang = _blend(ang, a_depth, kk.astype(np.float32))
        info["depth"] = True
    ang = cv2.resize(np.cos(2 * ang).astype(np.float32), (W0, H0)), cv2.resize(np.sin(2 * ang).astype(np.float32), (W0, H0))
    ang = (0.5 * np.arctan2(ang[1], ang[0])).astype(np.float32)
    if verbose:
        print(f"flow_field: {name}: sources {info}")
    return ang, info


def with_volume(a, picture):
    """(2026-12-06, the word 'volumen') the flow turned round the form: where the surface turns (DSINE normals), the
    strokes run across the turn - round the cheek, the shoulder, the stone - mixed in by COLOR_VOLUME_FLOW and by how
    strongly the surface turns there. Flat parts keep the flow they had."""
    try:
        import settings as S
        if not bool(getattr(S, "COLOR_VOLUME", False)) or a is None:
            return a
        import poteza_volumen as PV
        out = PV.ensure(picture)
        n = cv2.imread(os.path.join(out, "normale.png")) if out else None
        if n is None:
            return a
        H, W = a.shape
        n = cv2.resize(n, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 127.5 - 1.0
        nx, ny = n[..., 0], -n[..., 1]                                # image y points down
        th = np.arctan2(ny, nx) + np.pi / 2                          # across the slope: round the form
        w = np.clip(2.0 * np.hypot(nx, ny), 0.0, 1.0) * float(getattr(S, "COLOR_VOLUME_FLOW", 0.6))
        c = (1 - w) * np.cos(2 * a) + w * np.cos(2 * th)
        s_ = (1 - w) * np.sin(2 * a) + w * np.sin(2 * th)
        print(f"flow_field: round the form (volumen): mixed in on {100 * float((w > 0.2).mean()):.0f}% of the picture")
        return (0.5 * np.arctan2(s_, c)).astype(a.dtype)
    except Exception as e:
        print(f"flow_field: no volume ({e})")
        return a


def get(picture, recompute=False):
    """The cached flow of a picture (ko/comfy/<name>_flow.npy), computed when missing. None if it cannot be made."""
    name = os.path.splitext(os.path.basename(picture))[0]
    p = os.path.join(COMFY, f"{name}_flow.npy")
    if os.path.isfile(p) and not recompute:
        a = np.load(p)
        im = cv2.imread(picture)
        if im is not None and a.shape == im.shape[:2]:
            return with_volume(a, picture)
    try:
        a, _ = compute(picture)
        os.makedirs(COMFY, exist_ok=True)
        np.save(p, a)
        return with_volume(a, picture)
    except Exception as e:
        print(f"flow_field: not available for {name} ({e})")
        return None


def for_size(a, shape):
    """The flow resized to another picture of the same scene (doubled-angle resize)."""
    h, w = shape[:2]
    if a.shape == (h, w):
        return a
    c = cv2.resize(np.cos(2 * a).astype(np.float32), (w, h))
    s = cv2.resize(np.sin(2 * a).astype(np.float32), (w, h))
    return (0.5 * np.arctan2(s, c)).astype(np.float32)


def picture_of(picture, a, out_png, step=12):
    img = cv2.imread(picture)
    s = 700 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s)
    a = for_size(a, img.shape)
    can = (img * 0.35 + 165).astype(np.uint8)
    for y in range(step // 2, img.shape[0], step):
        for x in range(step // 2, img.shape[1], step):
            d = np.array([np.cos(a[y, x]), np.sin(a[y, x])]) * step * 0.45
            cv2.line(can, (int(x - d[0]), int(y - d[1])), (int(x + d[0]), int(y + d[1])), (50, 40, 30), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, can)


if __name__ == "__main__":
    pic = sys.argv[1]
    a = get(pic, recompute=True)
    if a is not None:
        out = os.path.join(COMFY, os.path.splitext(os.path.basename(pic))[0] + "_flow.png")
        picture_of(pic, a, out)
        print("saved", out)
