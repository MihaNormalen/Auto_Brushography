"""poteza_volumen.py - a line drawing with volume and with stroke widths by depth (2026-12-06). Runs without Claude:
ComfyUI on domimik makes the maps and the drawing, this computer only thickens and thins.

    python poteza_volumen.py <photo> [out_folder] [--prompt "river in a forest"] [--moc 0.45] [--sirina v1|v2|oboje|ne]

1. ComfyUI: normals (DSINE) and depth (Depth Anything V2) of the photo,
2. ComfyUI: your Poteza2 workflow (ko/comfy/workflows/Poteza2-transfer.json) + a ControlNet for normals (normalbae) fed with
   the DSINE map beside the depth ControlNet -> the drawing follows the form (volume),
3. here: stroke widths by DEPTH PLANES (4 planes, smoothed into whole areas so a shape keeps one width):
   v1 = the drawn strokes thickened in front, thinned behind; v2 = the centre lines, one width per plane (1-4 px).
Files in out_folder: normale.png, globina.png, poteza2_dsine.png, sirina_v1.png, sirina_v2.png."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def arg(name, default):
    a = sys.argv
    return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else default


def comfy_maps_and_drawing(photo, out, prompt, moc):
    import comfy_client as CC
    for node, name in (("DSINE-NormalMapPreprocessor", "normale.png"), ("DepthAnythingV2Preprocessor", "globina.png")):
        w = {"1": {"class_type": "LoadImage", "inputs": {"image": "x"}},
             "2": {"class_type": node, "inputs": {"image": ["1", 0], "resolution": 768}},
             "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": name[:-4]}}}
        if node.startswith("DepthAnything"):
            w["2"]["inputs"]["ckpt_name"] = "depth_anything_v2_vitl.pth"
        CC.run(w, photo, os.path.join(out, name), wait_s=600)
    wf = CC.load_workflow(os.path.join(HERE, "ko", "comfy", "workflows", "Poteza2-transfer.json"))
    wf["12"]["inputs"]["image"] = CC.upload(photo)
    if prompt:
        wf["6"]["inputs"]["text"] = "simple_1  simple drawing,linija, " + prompt
    wf["900"] = {"class_type": "LoadImage", "inputs": {"image": CC.upload(os.path.join(out, "normale.png"))}}
    wf["951"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "1.5/control_v11p_sd15_normalbae_fp16.safetensors"}}
    last = wf["3"]["inputs"]["positive"][0]
    wf["950"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {"positive": [last, 0], "negative": [last, 1], "control_net": ["951", 0],
                 "image": ["900", 0], "strength": float(moc), "start_percent": 0.0, "end_percent": 1.0}}
    wf["3"]["inputs"]["positive"], wf["3"]["inputs"]["negative"] = ["950", 0], ["950", 1]
    CC.run(wf, "-", os.path.join(out, "poteza2_dsine.png"), wait_s=900)


def depth_planes(depth, shape, n=4):
    H, W = shape
    dep = cv2.resize(depth, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    _, lab, cen = cv2.kmeans(dep.reshape(-1, 1), n, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                             cv2.KMEANS_PP_CENTERS)
    rank = np.zeros(n, int); rank[np.argsort(cen.ravel())] = np.arange(n)          # 0 far ... n-1 near (bright = near)
    return cv2.medianBlur(rank[lab.ravel()].reshape(H, W).astype(np.uint8), max(15, (min(H, W) // 25) | 1))


def widths(line, depth, out):
    from skimage.morphology import skeletonize
    H, W = line.shape
    planes = depth_planes(depth, (H, W))
    ink = line < 128
    sk = skeletonize(ink).astype(np.uint8)
    thick = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    v1 = np.where(planes >= 3, thick, np.where(planes == 2, ink, np.where(planes == 1, ink & (cv2.erode(ink.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0) | (sk > 0), sk > 0)))
    v2 = np.zeros((H, W), bool)
    for pl, w in ((0, 1), (1, 2), (2, 3), (3, 4)):
        m = sk if w == 1 else cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w)))
        v2 |= (m > 0) & (planes == pl)
    for name, m in (("sirina_v1.png", v1), ("sirina_v2.png", v2)):
        cv2.imwrite(os.path.join(out, name), np.where(m, 0, 255).astype(np.uint8))
        print("saved", os.path.join(out, name))


def ensure(picture):
    """(for make, the word 'volumen') the drawing with volume of a picture, made ONCE and kept in ko/comfy/<name>_volumen/
    (normale.png, globina.png, poteza2_dsine.png, sirina_v1.png, sirina_v2.png). -> that folder, or None (no ComfyUI)."""
    import settings as S
    name = os.path.splitext(os.path.basename(picture))[0]
    out = os.path.join(HERE, "ko", "comfy", name + "_volumen")
    if not os.path.isfile(os.path.join(out, "poteza2_dsine.png")):
        os.makedirs(out, exist_ok=True)
        try:
            print(f"volumen: the drawing with volume of {name} (ComfyUI: DSINE, depth, Poteza2) - once per picture")
            comfy_maps_and_drawing(picture, out, str(getattr(S, "COLOR_VOLUME_PROMPT", "") or ""), float(getattr(S, "COLOR_VOLUME_STRENGTH", 0.45)))
        except BaseException as e:
            print(f"volumen: not made ({e})")
            return None
    if not os.path.isfile(os.path.join(out, "sirina_v1.png")):
        widths(cv2.imread(os.path.join(out, "poteza2_dsine.png"), 0), cv2.imread(os.path.join(out, "globina.png"), 0), out)
    return out


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        sys.exit(__doc__)
    photo = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else os.path.join(HERE, "ko", "volumen")
    os.makedirs(out, exist_ok=True)
    comfy_maps_and_drawing(photo, out, arg("--prompt", ""), arg("--moc", "0.45"))
    if arg("--sirina", "oboje") != "ne":
        widths(cv2.imread(os.path.join(out, "poteza2_dsine.png"), 0), cv2.imread(os.path.join(out, "globina.png"), 0), out)


if __name__ == "__main__":
    main()
