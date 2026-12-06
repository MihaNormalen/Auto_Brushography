"""eva_portret.py - a picture to the brushograph in one command (2026-12-06). The machine looks at WHAT it got and chooses HOW:

    python eva_portret.py                                  the portrait chosen on EVA's panel (ko\\portret_dominik.jpg)
    python eva_portret.py --risba                          the drawing sent from EVA's panel (ko\\portret_dominik_risba.png)
    python eva_portret.py <any picture>                    any picture
    python eva_portret.py --zadnji                         EVA's newest portrait (ko\\eva\\portret_*.jpg)
    --nacin "komplementarna podslikava"                    the words (for a tonal picture)
    --kot poteze | slika                                   override the choice
    --min 12                                               a drawing: simpler, to about 12 min (risba_poenostavi.py); 0 = as it is
    --barva 4                                              a drawing in ONE paint: the colour of cup 4 (python eva_portret.py --barve)
    --barvanje tutti|prostor|komplement [--vrsta opaque|transparent]   a drawing in colour, stroke by stroke (risba_barve.py)

THE GENERAL RULE (realisation by the kind of picture, not by where it came from):
  * a FLAT picture - a line or stroke drawing, a poster: most of it lies in a few colours (>= FLAT_SHARE within dE 10 of 8
    colours) -> paint.py: every colour one layer of strokes (a black drawing = black strokes), no colour plan, no test strokes;
  * a TONAL picture - a photo, a painting: continuous values -> color_paint.py make: the colour plan, glazes, layers, words.
Measured: drawings (Poteza2, widths, the tree in strokes) 0.81-0.95, photos 0.36-0.52."""
import glob
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
KO = os.path.join(HERE, "ko")
FLAT_SHARE = 0.70
DRAWING_MIN = 12.0                # a drawing in strokes is made simpler to about this many minutes (--min 0 = as it is)


def flatness(path, k=8):
    """the share of the picture that lies within dE 10 of its k main colours (Lab, k-means on a 400 px copy)."""
    import cv2
    import numpy as np
    im = cv2.imread(path)
    if im is None:
        sys.exit(f"cannot read {path}")
    h, w = im.shape[:2]
    s = 400 / max(h, w)
    im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    _, lb, c = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1), 2, cv2.KMEANS_PP_CENTERS)
    return float((np.linalg.norm(lab - c[lb.ravel()], axis=1) < 10).mean())


SL_NAMES = {"yellow": "rumena", "magenta": "magenta", "cobalt blue": "kobaltno modra", "green": "zelena", "black": "črna", "white": "bela"}


def cup_choices():
    """the filled cups a drawing can be drawn in: [{n, name, kind, css}] (no whites: a white line on white paper is nothing)."""
    import cups as CUPS
    from color_paint import PAINTS
    cs = CUPS.load()
    names = {}
    for d in PAINTS.values():
        try:
            c = CUPS.cup_for(cs, d["row"], d.get("kind", "transparent"))
            if c:
                names[c["n"]] = (d["show"], d["row"])
        except Exception:
            pass
    out = []
    for c in cs["cups"]:
        name, row = names.get(c["n"], (f"cup {c['n']}", ""))
        if not c.get("filled") or row == "white":
            continue
        base = name.replace("opaque ", "")
        sl = SL_NAMES.get(base, base) + (" pokrivna" if c["kind"] == "opaque" else " prozorna")
        out.append({"n": c["n"], "name": name, "sl": sl, "kind": c["kind"], "css": "#%02x%02x%02x" % tuple(int(v) for v in recolour_rgb(c))})
    return out


def recolour_rgb(cup):
    """the colour a drawing is given so paint.py takes it from this cup: the cup's hue at full strength (a glaze looks dark in its
    cup, so its own camera colour would read as black); a dark cup = black."""
    import cv2
    import numpy as np
    if cup.get("dark"):
        return (0, 0, 0)
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[cup["hue"], 255, 210]]]), cv2.COLOR_HSV2RGB)[0, 0])


def recolour(pic, n):
    """(2026-12-06) the drawing in ONE paint: every mark of ink gets the colour of cup n -> (new picture, the cup's kind, its name)."""
    import cv2
    import numpy as np
    import cups as CUPS
    cup = next((c for c in CUPS.load()["cups"] if c["n"] == n), None)
    if cup is None or not cup.get("filled"):
        sys.exit(f"cup {n} is not in the palette or not filled")
    g = cv2.imread(pic, 0)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    im = np.full(g.shape + (3,), 255, np.uint8)
    im[ink > 0] = recolour_rgb(cup)[::-1]                                       # BGR for imwrite
    out = os.path.splitext(pic)[0] + f"_cup{n}.png"
    cv2.imwrite(out, im)
    name = next((c["name"] for c in cup_choices() if c["n"] == n), f"cup {n}")
    return out, cup["kind"], name


def arg(a, name):
    return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else None


def main():
    a = sys.argv[1:]
    if "--barve" in a:                 # the panel asks which paints there are
        import json
        print(json.dumps(cup_choices()))
        return
    nacin, kot = arg(a, "--nacin"), arg(a, "--kot")
    free = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--nacin", "--kot", "--min", "--barva", "--barvanje", "--vrsta"))]
    if free:
        pic = os.path.abspath(free[0])
    elif "--zadnji" in a:
        fs = sorted(glob.glob(os.path.join(KO, "eva", "portret_*.jpg")), key=os.path.getmtime)
        if not fs:
            sys.exit("EVA has no portraits in ko\\eva\\ yet")
        pic = fs[-1]
    else:
        pic = os.path.join(KO, "portret_dominik_risba.png" if "--risba" in a else "portret_dominik.jpg")
    if not os.path.isfile(pic):
        sys.exit(f"no {pic} - choose it on EVA's panel and send it")
    f = flatness(pic)
    how = kot or ("poteze" if f >= FLAT_SHARE else "slika")
    print(f"the picture: {pic}\n  flatness {f:.2f} (flat from {FLAT_SHARE}) -> "
          + ("STROKES: paint.py, every colour one layer" if how == "poteze" else "TONAL: color_paint.py, the colour plan")
          + (" (chosen with --kot)" if kot else ""))
    if how == "poteze":
        print("\nBEFORE THE START: a new sheet on the board, the cups of the drawing's colours filled, the brush clean, the camera not moved.")
        minutes = float(arg(a, "--min") or DRAWING_MIN)
        import risba_poenostavi as RP
        foto = os.path.join(KO, "portret_dominik.jpg")                      # EVA's drawing: the depth of its photo
        depth = RP.depth_of(foto) if os.path.basename(pic).startswith("portret_dominik_risba") and os.path.isfile(foto) else None
        if minutes > 0:                # (2026-12-06) simpler for a time budget: the strong strokes, line weight by strength
            pic = RP.simplify(pic, os.path.splitext(pic)[0] + "_poenostavljena.png", minutes, depth)[0]
        extra = []
        barvanje, vrsta = arg(a, "--barvanje"), arg(a, "--vrsta")
        if nacin:                      # (2026-12-06) the dictionary's words hold for a drawing too: tutti frutti, barvna perspektiva ...
            import settings as S
            import slovar
            slovar.apply(nacin, S)
            barvanje = barvanje or getattr(S, "RISBA_BARVANJE", None)
            vrsta = vrsta or getattr(S, "RISBA_VRSTA", None)
        if barvanje:                   # colour by the stroke's role: tutti (random), prostor (warm near, cold far), komplement
            import risba_barve as RB
            kind = vrsta or "opaque"
            pic = RB.colour(pic, os.path.splitext(pic)[0] + "_" + barvanje + ".png", barvanje, kind, arg(a, "--barva"), depth)
            extra = ["--cups", kind]
        elif arg(a, "--barva"):          # ONE paint chosen on the panel: the drawing takes that cup's colour, only that kind of cup
            pic, kind, name = recolour(pic, int(arg(a, "--barva")))
            extra = ["--cups", kind]
            print(f"  in one paint: {name} (cup {arg(a, '--barva')}, {kind}) -> {pic}")
        if "--yes" not in a and input("Start? [y/N] ").strip().lower() != "y":
            sys.exit("not started")
        cmd = [sys.executable, os.path.join(HERE, "paint.py"), pic] + extra
    else:
        import settings as S
        url = str(getattr(S, "COMFY_URL", "http://100.115.80.121:8188")).rstrip("/")
        try:
            urllib.request.urlopen(url + "/system_stats", timeout=8).read()
            print(f"ComfyUI answers ({url})")
        except Exception as e:
            sys.exit(f"ComfyUI does not answer at {url} ({e}) - switch on the computer at home (domimik) first")
        print("\nBEFORE THE START: a new sheet on the board, the brush clean, the camera not moved (python calibrate_dots.py if it was).")
        if "--yes" not in a and input("Start? [y/N] ").strip().lower() != "y":   # --yes: EVA's panel starts it
            sys.exit("not started")
        cmd = [sys.executable, os.path.join(HERE, "color_paint.py"), "make", pic] + (["--nacin", nacin] if nacin else [])
    stale = os.path.join(KO, "FINISH")             # a 'finish' left from the last sheet must not end this one
    if os.path.isfile(stale):
        os.remove(stale)
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd, cwd=HERE))


if __name__ == "__main__":
    main()
