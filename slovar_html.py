"""slovar_html.py - the brushographer's words as a page in the browser (2026-11-30 night, the user's idea): choose the
language, open the dictionary, write the prompt -> it is analysed (understood / unknown / the settings it sets), a preview
(the colour depth key on the picture, the paints of the picture by the forecast and by this sheet), and the command for
the machine (or ko/nacin.txt). Made from slovar.py (one dictionary) and the plan of the last make; works offline.

    python slovar_html.py            -> slovar.html beside it (open it in the browser)"""
import os, sys, json, base64, collections
HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.dirname(os.path.abspath(__file__))   # the machine folder (this file lives in it)
sys.path.insert(0, HERE)
import slovar
import cv2
import numpy as np


def b64(img, q=86):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def paints_info():
    """The paints of the picture: by the forecast of make, and by the passes painted on this sheet; their colours."""
    try:
        sys.path.insert(0, LIVE)
        cwd = os.getcwd(); os.chdir(LIVE)
        import color_paint as CP
        plan = json.load(open(CP.PLAN)); state = json.load(open(CP.STATE)) if os.path.isfile(CP.STATE) else {}
        fac = {p: CP.coat_factor(p, state) for p in plan["paints"]}
        out = []
        fc = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for x in plan.get("forecast", []):
            f = fc[x["paint"]]; f[0] += x["share"]; f[1] += x["gain"]; f[2] += 1
        done = collections.defaultdict(lambda: [0, 0.0])
        for x in plan["passes"]:
            d = done[x["paint"]]; d[0] += 1; d[1] += float(x.get("share") or 0)
        for p in plan["paints"]:
            if CP.is_white(p) and p != "white":
                b = CP.paint_bgr(p, fac)                         # a covering paint: as it is in its cup
            else:                                                # a glaze: one coat on the paper (the cup shows it dark)
                t, r = fac[p]
                b = tuple(int(v) for v in CP.to_bgr(np.clip(np.asarray(r) + np.asarray(t), 0, 1)[None, None, :])[0, 0])
            out.append({"p": p, "name": CP.label_of(p), "rgb": "#%02x%02x%02x" % (b[2], b[1], b[0]),
                        "f_share": round(fc[p][0], 3), "f_gain": round(fc[p][1], 2), "f_coats": fc[p][2],
                        "d_passes": done[p][0], "d_share": round(done[p][1], 3)})
        os.chdir(cwd)
        pic = cv2.imread(plan["image"]); sc = 640 / max(pic.shape[:2])
        pic_b64 = b64(cv2.resize(pic, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), 88)
        wfs = sorted(f for f in os.listdir(os.path.join(LIVE, "ko", "comfy", "workflows")) if f.endswith(".json"))
        return {"picture": os.path.basename(plan["image"]), "picture_b64": pic_b64, "workflows": wfs,
                "next": len(plan["passes"]) + 1, "paints": out}
    except Exception as e:
        print("(no paints from the plan:", e, ")")
        return {"picture": None, "picture_b64": None, "workflows": [], "next": 1, "paints": []}


def previews():
    """Pictures of what a word does, where there is one (made by the tests of 30.11)."""
    pv = {}
    PV = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--pv=")), HERE)   # the folder with the test pictures
    f = os.path.join(PV, "okrepi_plane_primerjava.jpg")
    if os.path.isfile(f):
        a = cv2.imread(f); h = a.shape[0]; w = (a.shape[1] - 16) // 3
        cells = [a[48:, i * (w + 8):i * (w + 8) + w] for i in range(3)]
        pv["_base"] = b64(cells[0]); pv["planes_strong"] = b64(cells[1]); pv["planes_inverted"] = b64(cells[2])
    f = os.path.join(PV, "predogled_bela_kontrast.jpg")
    if os.path.isfile(f):
        pv["preview_strokes"] = b64(cv2.imread(f)[56:])
    f = os.path.join(PV, "smer_zadaj_po_obliki.jpg")
    if os.path.isfile(f):
        a = cv2.imread(f); half = a.shape[0] // 2
        pv["far_flat"] = b64(a[56:half]); pv["far_form"] = b64(a[half + 56:])
    return pv


def main():
    entries = [{"key": e[0], "ph": e[1], "set": {k: (list(v) if isinstance(v, tuple) else v) for k, v in e[2].items()},
                "sl": e[3], "en": e[4], "live": e[5]} for e in slovar.E]
    data = {"entries": entries, "info": paints_info(), "pv": previews(), "demo": "--demo" in sys.argv}
    html = open(os.path.join(HERE, "slovar_template.html"), encoding="utf-8").read()
    html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    out = args[0] if args else os.path.join(HERE, "slovar.html")
    open(out, "w", encoding="utf-8").write(html)
    print("saved", out, f"({len(entries)} words, {len(data['info']['paints'])} paints, {len(data['pv'])} pictures)")


if __name__ == "__main__":
    main()
