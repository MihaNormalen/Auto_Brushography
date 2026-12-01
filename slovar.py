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
    ("as_before", {"sl": ["kot prej", "kot pred nadgradnjami"], "en": ["as before"], "de": ["wie vorher"], "fr": ["comme avant"]},
     {"COLOR_INFILL_STYLE": ("bands", "bands", "bands"), "COLOR_SHAPES": False, "COLOR_WHOLE_SHAPES": False, "FLOW_STROKES": False,
      "FLOW_SHAPE_CUT": False, "COLOR_LAYERS": False, "COLOR_SCREENS": False, "COLOR_KEY": False, "COLOR_SHAPE_KEYS": 0,
      "COLOR_PROTECT": False, "COLOR_CONNECT_MM": 0.0, "COLOR_FACE_LINES": False, "COLOR_FINISH_EDGES_WHERE": "all",
      "COLOR_EDGE_PASSES_MAX": 4, "COLOR_LIGHT_PASSES_MAX": 3},
     "kot pred nadgradnjami lika (stanje 23. 11.): barvne lise in pasovi, brez delov in oblik, brez poteze po obliki, brez plasti in ekranov; ostane le hitrejše sušenje",
     "as before the upgrades of the figure (state of 23 Nov): colour patches and bands, no parts or shapes, no strokes along the form, no layers or screens; only the faster drying stays", True),
    ("impressionist", {"sl": ["impresionistično", "impresionizem"], "en": ["impressionist", "impressionistic"], "de": ["impressionistisch"],
                       "fr": ["impressionniste"]},
     {"COLOR_INFILL_STYLE": ("bands", "voronoi", "voronoi"), "COLOR_SHAPES": False, "COLOR_WHOLE_SHAPES": False, "COLOR_CONNECT_MM": 0.0,
      "COLOR_MASK_SMOOTH_MM": (3.0, 1.5, 1.0), "COLOR_EDGE_PASSES_MAX": 0, "COLOR_DARK_TARGET": 55.0, "COLOR_CHROMA_BOOST": 1.15,
      "LEAF_TARGET_MM": 8.0, "LEAF_ASPECT": (1.5, 3.0)},
     "impresionizem (Muhovič): kratke geste in barvne lise druga ob drugi (točkovna gramatika, optično mešanje), odprte oblike brez risbe, svetle in čiste barve",
     "impressionism (Muhovič): short gestures and colour patches side by side (point grammar, optical mixing), open forms without drawing, light pure colours", True),
    ("expressive", {"sl": ["ekspresivno", "ekspresionizem"], "en": ["expressive", "expressionist"], "de": ["expressiv", "expressionistisch"],
                    "fr": ["expressif", "expressionniste"]},
     {"COLOR_CHROMA_BOOST": 1.4, "COLOR_MODULATION": 10.0, "COLOR_LIGHTNESS_WEIGHT": (1.2, 1.0, 0.8),
      "COLOR_PREFER": ("opaque", "opaque", "glaze"), "LEAF_TARGET_MM": 18.0, "LEAF_WIDTH_MM": (6.0, 20.0), "LEAF_ASPECT": (3.0, 7.0),
      "LEAF_VEIN_VARIETY": 0.5, "FLOW_MAX_LEN_MM": 130.0, "FLOW_MAX_BEND_COS": 0.6, "COLOR_FINISH_EDGES_WHERE": "all",
      "COLOR_EDGE_PASSES_MAX": 3, "COLOR_EDGE_REAL_LINES": False, "COLOR_STOP_GAIN": 0.4},
     "ekspresionizem (Muhovič): močne čiste barve, veliki kontrasti, redukcija na bistveno - barve ×1,4, močan topel-hladen kontrast, barva pred vrednostjo, kritne barve, dolge široke poteze z gesto, krepki obrisi, konča prej",
     "expressionism (Muhovič): strong pure colours, big contrasts, reduction to the essential - colours ×1.4, strong warm-cool contrast, colour before value, opaque paints, long broad gestural strokes, bold outlines, stops earlier", True),
    ("wet_in_wet", {"sl": ["mokro v mokro"], "en": ["wet in wet", "wet-on-wet"], "de": ["nass in nass"], "fr": ["mouillé sur mouillé", "humide sur humide"]},
     {"COLOR_WET_IN_WET": True, "COLOR_AVOID_WET": False, "COLOR_NO_WAIT_CHAIN": 4, "COLOR_NO_WAIT_CHAIN_MAX": 6,
      "COLOR_WET_MAX_SHARE": 1.0, "COLOR_NO_WAIT_GAP_MM": 0.0, "COLOR_DRY_MIN": 12.0, "COLOR_DRY_CHECK_MIN": 0.0},
     "mokro v mokro: nanosi namerno gredo v še mokro barvo (do 4-6 zapored brez čakanja), barve se zlijejo na listu; nato kratko sušenje brez preverjanja",
     "wet in wet: passes go into the still wet paint on purpose (4-6 in a row without waiting), the colours merge on the sheet; then a short drying without the check", True),
    ("sfumato", {"sl": ["sfumato", "zabrisano"], "en": ["sfumato", "smoky"], "de": ["Sfumato"], "fr": ["sfumato", "estompé"]},
     {"COLOR_CRISP_EDGES": False, "COLOR_SCREENS": False, "COLOR_MASK_SMOOTH_MM": (6.0, 4.0, 3.0), "COLOR_EDGE_PASSES_MAX": 0,
      "COLOR_PREFER": ("glaze", "glaze", "glaze")},
     "sfumato (Leonardo; Muhovič: modelacija + zračna perspektiva, na grizaju v umbri do 30 tankih lazur): mehki, dimni prehodi - brez ostrih robov in ekranov, zglajene ploskve, brez risbe, same lazure (s »podslikavo v tonu« v umbri, ko bo zgrajena)",
     "sfumato (Leonardo): soft, smoky transitions without hard outlines - no crisp edges or screens, smoother areas, no drawing, glazes only", True),
    ("chiaroscuro", {"sl": ["chiaroscuro", "svetlo-temno", "svetlo temno"], "en": ["chiaroscuro"], "de": ["Helldunkel", "Chiaroscuro"],
                     "fr": ["clair-obscur", "chiaroscuro"]},
     {"COLOR_LIGHTNESS_WEIGHT": (3.0, 2.5, 2.0), "COLOR_REACHABLE_MAX_LIFT": 0.0, "COLOR_DARK_TARGET": 32.0,
      "COLOR_LIGHTS_DL": 4.0, "COLOR_LIGHT_PASSES_MAX": 2, "COLOR_WHITE_MAX_SHARE": 0.12, "COLOR_MASK_SMOOTH_MM": (5.0, 3.0, 2.0),
      "COLOR_EDGE_PASSES_MAX": 1},
     "chiaro-scuro (Muhovič): mase svetlega in temnega so pomembnejše od natančnega obrisa - vrednost pred barvo, globlje teme, ki ostanejo temne, večje mase, malo risbe, več poudarkov luči, bela lokalno",
     "chiaroscuro (Muhovič): the masses of light and dark matter more than the exact outline - value before colour, deeper darks, bigger masses, little drawing, more light accents, white kept local", True),
    ("tenebrism", {"sl": ["tenebrizem"], "en": ["tenebrism"], "de": ["Tenebrismus"], "fr": ["ténébrisme"]},
     {"COLOR_LIGHTNESS_WEIGHT": (3.5, 3.0, 2.5), "COLOR_REACHABLE_MAX_LIFT": 0.0, "COLOR_DARK_TARGET": 24.0, "COLOR_WHITE_MAX_SHARE": 0.08,
      "COLOR_LIGHTS_DL": 3.0, "COLOR_LIGHT_PASSES_MAX": 2, "COLOR_MASK_SMOOTH_MM": (6.0, 4.0, 2.5), "COLOR_EDGE_PASSES_MAX": 0},
     "tenebrizem (skrajni chiaro-scuro): temne figure, diskretno osvetljene iz enega vira - zelo globoke teme, luči redke in lokalne, brez risbe",
     "tenebrism (extreme chiaroscuro): dark figures lit discreetly from one source - very deep darks, rare local lights, no drawing", True),
    ("alla_prima", {"sl": ["alla prima", "naravnost"], "en": ["alla prima", "direct painting"], "de": ["alla prima", "Primamalerei"], "fr": ["alla prima", "premier jet"]},
     {"COLOR_PREFER": ("opaque", "opaque", "opaque"), "COLOR_UNDERPAINT": None, "COLOR_EDGE_PASSES_MAX": 0, "COLOR_WET_IN_WET": True,
      "COLOR_AVOID_WET": False, "COLOR_LAYERS": False, "COLOR_NO_WAIT_CHAIN": 4, "COLOR_WET_MAX_SHARE": 1.0},
     "alla prima (Muhovič): neposredno na nepodslikano podlago, brez risbe in lazur - kritne barve, brez plasti in podslikave, mokro v mokro",
     "alla prima (Muhovič): directly on an un-underpainted ground, without drawing and glazes - opaque paints, no layers or underpainting, wet in wet", True),
    ("ground_tone", {"sl": ["podslikava v tonu", "tonska podslikava"], "en": ["toned ground", "imprimatura"],
                     "de": ["getönter Grund", "Imprimitur"], "fr": ["fond teinté", "imprimature"]},
     {"COLOR_UNDERPAINT": "tone"},
     "pred prvim nanosom en ali dva prosojna nanosa srednjega tona čez vse razen luči: slika dobi vrednost, deli se povežejo",
     "before the first pass one or two transparent mid-tone glazes over all but the lights: the picture gets its value, the parts join", False),
    ("ground_complement", {"sl": ["komplementarna podslikava"], "en": ["complementary underpainting"],
                           "de": ["komplementäre Untermalung"], "fr": ["sous-couche complémentaire"]},
     {"COLOR_UNDERPAINT": "complement"},
     "pod vsakim delom njegova nasprotna barva (rdeča pod zeleno, zelena pod kožo), da barva čez njo žari",
     "under every part its opposite colour (red under green, green under skin), so the colour over it glows", False),
    ("ground_both", {"sl": ["podslikava v tonu in komplementarna"], "en": ["toned and complementary ground"],
                     "de": ["getönter und komplementärer Grund"], "fr": ["fond teinté et complémentaire"]},
     {"COLOR_UNDERPAINT": "both"}, "najprej ton čez vse, nato komplementarno po delih", "first the tone over all, then the complements by parts", False),
    ("ground_none", {"sl": ["brez podslikave"], "en": ["no underpainting"], "de": ["ohne Untermalung"], "fr": ["sans sous-couche"]},
     {"COLOR_UNDERPAINT": None}, "brez podslikave (kot doslej)", "no underpainting (as before)", True),
    ("inpaint_on", {"sl": ["z vslikavanjem", "vslikavanje"], "en": ["with inpainting", "inpainting"], "de": ["mit Inpainting", "Inpainting"],
                    "fr": ["avec inpainting", "inpainting"]},
     {"COLOR_LAYERS": True, "COLOR_LAYER_INPAINT": True},
     "po plasteh, ozadje pod figuro vslikano (prostor teče za njo)", "in layers, the background under the figure inpainted (the space runs behind her)", True),
    ("inpaint_off", {"sl": ["brez vslikavanja"], "en": ["without inpainting", "no inpainting"], "de": ["ohne Inpainting"], "fr": ["sans inpainting"]},
     {"COLOR_LAYERS": True, "COLOR_LAYER_INPAINT": False},
     "po plasteh, ozadje le okrog figure; pod figuro papir do plasti figure", "in layers, the background only round the figure; under it the paper waits for the figure", True),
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
    _say = say

    def say(t):                                   # a terminal that cannot show č/š/ž must never stop the run
        try:
            _say(t)
        except UnicodeEncodeError:
            _say(unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode())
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
