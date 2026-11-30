"""keeper.py - THE KEEPER OF RELATIONS (2026-11-30, the user: 'her left arm at the bend has one grey, the edge is dark and the
space collapses; that is how we hold the figure together, and the lights'; Muhovič, PROSTORSKI KLJUČI 2: every body has its own
light pattern). After a photo: pairs of neighbouring parts of the figure (hair, face, neck and chest, the arms, torso, legs,
the ground round them) - is the lighter one of the pair (in the target) still the lighter one on the sheet, and by enough?
And the figure's outline: is the sign of its contrast against what is behind it kept? For now it only REPORTS (printout +
ko/cp_keeper.txt); it does not steer the choice of a pass yet.
Needs ko/comfy/<name>_mp_parts.npy (MediaPipe: 1 hair, 2 skin, 3 face, 4 clothes) and <name>_pose.npy; without them: silent."""
import os
import numpy as np
import cv2

NAMES = {"her left arm": "her left arm", "her right arm": "her right arm"}


def _parts(image, hw):
    name = os.path.splitext(os.path.basename(image))[0]
    comfy = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ko", "comfy")
    pp, po = os.path.join(comfy, f"{name}_mp_parts.npy"), os.path.join(comfy, f"{name}_pose.npy")
    if not (os.path.isfile(pp) and os.path.isfile(po)):
        return None
    Hw, Ww = hw
    mp0 = np.load(pp); ph, pw = mp0.shape
    mp = cv2.resize(mp0, (Ww, Hw), interpolation=cv2.INTER_NEAREST)
    P = np.load(po)[:, :2].astype(np.float32); P[:, 0] *= Ww / pw; P[:, 1] *= Hw / ph
    yy, xx = np.mgrid[0:Hw, 0:Ww].astype(np.float32)

    def seg_d(a, b):
        A, B = P[a], P[b]; AB = B - A; L2 = float(AB @ AB) + 1e-6
        t = np.clip(((xx - A[0]) * AB[0] + (yy - A[1]) * AB[1]) / L2, 0, 1)
        return np.hypot(xx - (A[0] + t * AB[0]), yy - (A[1] + t * AB[1]))
    dL = np.minimum(seg_d(11, 13), seg_d(13, 15)); dR = np.minimum(seg_d(12, 14), seg_d(14, 16))
    hip_y = float((P[23][1] + P[24][1]) / 2)
    skin = mp == 2; arm_r = 0.07 * Ww
    R = {"her left arm": skin & (dL < dR) & (dL < arm_r), "her right arm": skin & (dR <= dL) & (dR < arm_r)}
    R["neck, chest"] = skin & ~R["her left arm"] & ~R["her right arm"]
    R["face"] = mp == 3; R["hair"] = mp == 1
    R["torso"] = (mp == 4) & (yy < hip_y); R["legs"] = (mp == 4) & (yy >= hip_y)
    person = mp > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(Ww * 0.04) + 1, 2 * int(Ww * 0.04) + 1))
    ring = (cv2.dilate(person.astype(np.uint8), k) > 0) & ~person
    cx = float(xx[person].mean()) if person.any() else Ww / 2
    R["ground right"] = ring & (xx >= cx); R["ground left"] = ring & (xx < cx)
    R = {n: m for n, m in R.items() if m.sum() >= 30}
    names = list(R); k3 = np.ones((7, 7), np.uint8)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if int(((cv2.dilate(R[a].astype(np.uint8), k3) > 0) & R[b]).sum()) > 15]
    return R, pairs, person


def report(image, target_lab, sheet_lab, out_txt=None, min_dl=3.0):
    """Prints the pairs not kept (flipped / collapsed) and the share of the outline flipped. -> list of (a, b, state, dT, dS)."""
    got = _parts(image, target_lab.shape[:2])
    if got is None:
        return []
    R, pairs, person = got
    Lt, Ls = target_lab[..., 0], sheet_lab[..., 0]
    bad = []
    for a, b in pairs:
        dt = float(np.median(Lt[R[a]]) - np.median(Lt[R[b]])); ds = float(np.median(Ls[R[a]]) - np.median(Ls[R[b]]))
        if abs(dt) < min_dl:
            continue
        if np.sign(ds) != np.sign(dt):
            bad.append((a, b, "FLIPPED", dt, ds))
        elif abs(ds) < 0.35 * abs(dt):
            bad.append((a, b, "gone", dt, ds))
    # the outline: inside band vs outside band (3 px each side), sign of the contrast
    inn = person & ~(cv2.erode(person.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    out = (cv2.dilate(person.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~person
    ct = lambda L: cv2.GaussianBlur(np.where(inn, L, 0).astype(np.float32), (0, 0), 3) / np.maximum(cv2.GaussianBlur(inn.astype(np.float32), (0, 0), 3), 1e-3) \
        - cv2.GaussianBlur(np.where(out, L, 0).astype(np.float32), (0, 0), 3) / np.maximum(cv2.GaussianBlur(out.astype(np.float32), (0, 0), 3), 1e-3)
    edge = inn
    c_t, c_s = ct(Lt)[edge], ct(Ls)[edge]
    ok = np.abs(c_t) >= 4
    flip = float((np.sign(c_t[ok]) != np.sign(c_s[ok])).mean()) if ok.any() else 0.0
    lines = [f"   KEEPER OF RELATIONS: the figure's outline against the ground flipped on {100 * flip:.0f}% of its length"]
    for a, b, st, dt, ds in bad:
        lines.append(f"      {a} / {b}: {st} (the picture {dt:+.0f}, the sheet {ds:+.0f}) - "
                     + (f"{a} should be {'lighter' if dt > 0 else 'darker'} than {b}"))
    if not bad:
        lines.append("      all relations between the parts kept")
    print("\n".join(lines))
    if out_txt:
        try:
            open(out_txt, "a", encoding="utf-8").write("\n".join(lines) + "\n")
        except OSError:
            pass
    return bad
