"""slovar.py - THE BRUSHOGRAPHER'S WORDS (2026-11-30, the user's idea: 'okrepi plane' could be a prompt setting, 'risba
spredaj' / 'risba povsod' too). A small dictionary in four languages (sl / en / de / fr): a phrase -> settings for this run.

    python color_paint.py paint 49 --nacin "okrepi plane, risba spredaj"
    python color_paint.py paint 49 --nacin "strengthen the planes, drawing in front"
    ... or the phrases in ko/nacin.txt (one per line or separated by commas) - used by every run until the file is changed.

    python slovar.py              # the dictionary (and slovarcek.md beside it)
    python slovar.py "okrepi plane, široko"     # what these words would set (nothing is changed)

A phrase is recognised in any of the four languages, with or without diacritics, in any case. A word that is not in the
dictionary is reported, never guessed. The settings changed are printed at the start of the run."""
import os
import sys
import unicodedata

# (key, {lang: [phrases]}, {setting: value}, what it does (sl), what it does (en), works now?)
E = [
    ("planes_strong", {"sl": ["okrepi plane", "okrepi prostor"], "en": ["strengthen the planes", "stronger planes"],
                       "de": ["Ebenen verstärken", "Pläne verstärken"], "fr": ["renforcer les plans"]},
     {"COLOR_PLANE_KEY": 0.6},
     "barvni prostorski ključ: bližnji plani čistejši in toplejši, daljni zasivljeni, hladnejši in malo svetlejši (Muhovič, PROSTORSKI KLJUČI e; zračna perspektiva)",
     "colour depth key: near planes purer and warmer, far planes greyer, cooler and a little lighter", True),
    ("planes_inverted", {"sl": ["obrni plane"], "en": ["invert the planes"], "de": ["Ebenen umkehren"], "fr": ["inverser les plans"]},
     {"COLOR_PLANE_KEY_INVERT": True},
     "isti ključ obrnjen: spredaj svetlo in hladno, globlje vse bolj intenzivno (štejejo razlike, ne smer)",
     "the same key inverted: the front light and cool, the depth ever more intense (differences count, not the direction)", True),
    ("planes_off", {"sl": ["plani kot v predlogi"], "en": ["planes as in the picture"], "de": ["Ebenen wie im Bild"],
                    "fr": ["plans comme dans l'image"]},
     {"COLOR_PLANE_KEY": 0.0}, "brez barvnega ključa: barve plan kot v predlogi", "no colour depth key: the picture's own colours", True),
    ("drawing_front", {"sl": ["risba spredaj", "risba v sprednjem planu"], "en": ["drawing in front", "lines in front"],
                       "de": ["Zeichnung vorne"], "fr": ["dessin au premier plan", "dessin devant"]},
     {"COLOR_FINISH_EDGES_WHERE": "near"},
     "risba (robovi v zaključku) samo v bližnjih planih; daleč ostanejo obrisi odprti (ključ ostrine)",
     "the drawing (the finish's edges) only in the near planes; far away the outlines stay open (the sharpness key)", True),
    ("drawing_all", {"sl": ["risba povsod"], "en": ["drawing everywhere", "lines everywhere"], "de": ["Zeichnung überall"],
                     "fr": ["dessin partout"]},
     {"COLOR_FINISH_EDGES_WHERE": "all"}, "risba povsod (kot doslej)", "the drawing everywhere (as before)", True),
    ("drawing_none", {"sl": ["brez risbe"], "en": ["no drawing", "no lines"], "de": ["keine Zeichnung"], "fr": ["sans dessin"]},
     {"COLOR_EDGE_PASSES_MAX": 0}, "v zaključku nobenih robov", "no edges in the finish", True),
    ("broad", {"sl": ["široko", "široke poteze"], "en": ["broad", "broad strokes"], "de": ["breit", "breite Striche"],
               "fr": ["large", "touches larges"]},
     {"LEAF_TARGET_MM": 14.0, "LEAF_WIDTH_MM": (5.0, 18.0), "LEAF_ASPECT": (2.5, 5.0), "LEAF_VEIN_VARIETY": 0.1, "FLOW_DEPTH_SIZE": False},
     "široke, kratke poteze, kolikor čopič zmore; smer iz kart je le vodilo", "broad, short strokes, as wide as the brush goes", True),
    ("fine", {"sl": ["drobno", "drobne poteze"], "en": ["fine", "fine strokes"], "de": ["fein", "feine Striche"],
              "fr": ["fin", "touches fines"]},
     {"LEAF_TARGET_MM": 8.0, "LEAF_WIDTH_MM": (3.0, 10.0), "LEAF_ASPECT": (4.0, 10.0), "LEAF_VEIN_VARIETY": 0.4},
     "drobnejše, daljše poteze", "finer, longer strokes", True),
    ("whole_shapes", {"sl": ["po celih oblikah", "cele oblike"], "en": ["whole shapes", "by whole shapes"], "de": ["ganze Formen"],
                      "fr": ["formes entières"]},
     {"COLOR_WHOLE_SHAPES": True}, "nanos po celih oblikah (+ prave ploskve v drugih)", "a pass by whole shapes (+ real patches in others)", True),
    ("patches", {"sl": ["po lisah"], "en": ["in patches"], "de": ["in Flecken"], "fr": ["par taches"]},
     {"COLOR_WHOLE_SHAPES": False}, "nanos po lisah, kjer barva manjka (kot prej)", "a pass in patches where the colour is missing", True),
    ("connect", {"sl": ["poveži ploskve"], "en": ["connect the patches"], "de": ["Flächen verbinden"], "fr": ["relier les surfaces"]},
     {"COLOR_CONNECT_MM": 10.0}, "bližnje ploskve iste barve poveže v eno", "joins near patches of one paint into one", True),
    ("no_wait", {"sl": ["ne čakaj"], "en": ["don't wait", "do not wait"], "de": ["nicht warten"], "fr": ["sans attendre"]},
     {"COLOR_NO_WAIT_STOP_GAIN": 0.05, "COLOR_WET_MAX_SHARE": 0.9},
     "med sušenjem slika suhe dele že ob majhnem dobičku", "paints the dry parts while it dries, even for a small gain", True),
    ("patient", {"sl": ["potrpežljivo"], "en": ["patient", "patiently"], "de": ["geduldig"], "fr": ["patiemment"]},
     {"COLOR_NO_WAIT": False}, "vsak nanos se posuši in fotografira, preden gre naprej", "every pass dries and is photographed first", True),
    ("white_local", {"sl": ["bela lokalno"], "en": ["white stays local"], "de": ["Weiß nur lokal"], "fr": ["blanc local"]},
     {"COLOR_WHITE_MAX_SHARE": 0.12}, "bela le na majhnih mestih (ne mleči slike)", "white only in small places (no milky veil)", True),
    ("modulation", {"sl": ["tople luči hladne sence", "modulacija"], "en": ["warm lights cool shadows", "modulation"],
                    "de": ["warme Lichter kühle Schatten", "Modulation"], "fr": ["lumières chaudes ombres froides", "modulation"]},
     {"COLOR_MODULATION": 5.0}, "Cézannova modulacija: luči toplejše, sence hladnejše", "Cézanne's modulation: warmer lights, cooler shadows", True),
    ("no_modulation", {"sl": ["brez modulacije"], "en": ["no modulation"], "de": ["keine Modulation"], "fr": ["sans modulation"]},
     {"COLOR_MODULATION": 0.0}, "barve luči in senc kot v predlogi", "lights and shadows as in the picture", True),
    ("layers", {"sl": ["od zadaj naprej", "po plasteh"], "en": ["back to front", "in layers"], "de": ["von hinten nach vorne", "in Schichten"],
                "fr": ["de l'arrière vers l'avant", "par couches"]},
     {"COLOR_LAYERS": True}, "najprej ozadje, potem figura, potem celota", "the background first, then the figure, then the whole", True),
    ("all_at_once", {"sl": ["vse naenkrat"], "en": ["all at once"], "de": ["alles auf einmal"], "fr": ["tout à la fois"]},
     {"COLOR_LAYERS": False}, "cela slika hkrati, brez plasti", "the whole picture at once, no layers", True),
    ("screens", {"sl": ["ostri robovi spredaj"], "en": ["crisp front edges"], "de": ["scharfe Vorderkanten"], "fr": ["bords nets devant"]},
     {"COLOR_SCREENS": True}, "gramatika svetlostnih ekranov: oster je le rob sprednjega plana", "only the front plane's edge is crisp", True),
    ("face", {"sl": ["pogled na obraz"], "en": ["focus on the face"], "de": ["Blick aufs Gesicht"], "fr": ["regard sur le visage"]},
     {"COLOR_FOCUS_WEIGHT": (0.0, 2.0, 3.0)}, "obraz in močni kontrasti štejejo več", "the face and strong contrasts count more", True),
    ("preview_strokes", {"sl": ["predogled potez"], "en": ["stroke preview"], "de": ["Strichvorschau"], "fr": ["aperçu des traits"]},
     {"COLOR_PREVIEW_STROKES": True}, "predogled kaže trakove potez", "the preview shows the stroke ribbons", True),
    ("preview_patches", {"sl": ["predogled lis"], "en": ["patch preview"], "de": ["Fleckenvorschau"], "fr": ["aperçu des taches"]},
     {"COLOR_PREVIEW_STROKES": False}, "predogled kaže lise nanosa", "the preview shows the pass's patches", True),
    ("far_form", {"sl": ["zadaj po obliki"], "en": ["far by its form"], "de": ["hinten nach der Form"], "fr": ["le fond selon sa forme"]},
     {"FLOW_FAR_MODE": "form"}, "daljni plani po lastni obliki (nebo po oblakih, hribi navzdol po pobočju)",
     "far planes by their own form (sky by its clouds, hills down the slope)", False),
    ("far_flat", {"sl": ["zadaj vodoravno"], "en": ["far horizontal"], "de": ["hinten waagrecht"], "fr": ["le fond horizontal"]},
     {"FLOW_FAR_MODE": "horizontal"}, "daljni plani vodoravno", "far planes horizontal", False),
]


def norm(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    t = t.replace("’", "'")
    return " ".join(t.replace(";", " ").split())


def split(text):
    out = []
    for line in str(text).replace(";", ",").splitlines():
        out += [x.strip() for x in line.split(",") if x.strip() and not x.strip().startswith("#")]
    return out


def find(fragment):
    """The entry a fragment means: the same phrase, or (for phrases of two words or more) the phrase inside it."""
    f = norm(fragment)
    best = None
    for e in E:
        for lang, ps in e[1].items():
            for p in ps:
                q = norm(p)
                if f == q or (" " in q and q in f):
                    if best is None or len(q) > best[1]:
                        best = (e, len(q))
    return best[0] if best else None


def read(text):
    """-> (settings, understood [(phrase, entry)], unknown [phrase]). Later phrases win over earlier ones."""
    st, ok, bad = {}, [], []
    for frag in split(text):
        e = find(frag)
        if e is None:
            bad.append(frag)
            continue
        ok.append((frag, e))
        st.update(e[2])
    return st, ok, bad


def apply(text, settings_module, say=print):
    """Sets the settings of the phrases in `text` on the settings module for this run; prints what it understood."""
    st, ok, bad = read(text)
    for frag, e in ok:
        say(f"   nacin: '{frag}' -> {e[3]}" + ("" if e[5] else "   (NOT YET IN THE MACHINE: no effect yet)"))
    for k, v in st.items():
        setattr(settings_module, k, v)
    if st:
        say("   nacin: " + ", ".join(f"{k} = {v}" for k, v in st.items()))
    for b in bad:
        say(f"   nacin: '{b}' is not in the dictionary (python slovar.py lists it) - left out")
    return st


def markdown():
    L = ["# Slovarček čopičografa / Brushographer's words / Wörter / Mots", "",
         "Uporaba: `python color_paint.py paint N --nacin \"okrepi plane, risba spredaj\"` ali izrazi v `ko/nacin.txt`.",
         "Izraz deluje v kateremkoli od štirih jezikov, z ali brez šumnikov.", ""]
    for e in E:
        L.append(f"## {e[1]['sl'][0]}" + ("" if e[5] else "  *(še ni v stroju)*"))
        L.append("")
        for lang, name in (("sl", "SL"), ("en", "EN"), ("de", "DE"), ("fr", "FR")):
            L.append(f"- **{name}:** " + " · ".join(e[1][lang]))
        L.append(f"- *{e[3]}*")
        L.append(f"- *{e[4]}*")
        L.append("- nastavitve: " + ", ".join(f"`{k} = {v}`" for k, v in e[2].items()))
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        st, ok, bad = read(" ".join(sys.argv[1:]))
        for frag, e in ok:
            print(f"'{frag}' -> {e[1]['sl'][0]}: {e[3]}" + ("" if e[5] else "  (not yet in the machine)"))
            print("      " + ", ".join(f"{k} = {v}" for k, v in e[2].items()))
        for b in bad:
            print(f"'{b}' -> not in the dictionary")
    else:
        md = markdown()
        print(md)
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "slovarcek.md"), "w", encoding="utf-8").write(md)
