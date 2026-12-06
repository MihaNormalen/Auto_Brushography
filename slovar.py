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
    ("broad", {"sl": ["široka poteza", "široko", "široke poteze"], "en": ["broad stroke", "broad", "broad strokes"], "de": ["breit", "breite Striche"],
               "fr": ["large", "touches larges"]},
     {"LEAF_TARGET_MM": 14.0, "LEAF_WIDTH_MM": (5.0, 18.0), "LEAF_ASPECT": (2.5, 5.0), "LEAF_VEIN_VARIETY": 0.1, "FLOW_DEPTH_SIZE": False},
     "široke, kratke poteze, kolikor čopič zmore; smer iz kart je le vodilo", "broad, short strokes, as wide as the brush goes", True),
    ("fine", {"sl": ["drobna poteza", "drobno", "drobne poteze"], "en": ["fine stroke", "fine", "fine strokes"], "de": ["fein", "feine Striche"],
              "fr": ["fin", "touches fines"]},
     {"LEAF_TARGET_MM": 8.0, "LEAF_WIDTH_MM": (3.0, 10.0), "LEAF_ASPECT": (4.0, 10.0), "LEAF_VEIN_VARIETY": 0.4},
     "drobnejše, daljše poteze", "finer, longer strokes", True),
    ("whole_shapes", {"sl": ["po celih oblikah", "cele oblike"], "en": ["whole shapes", "by whole shapes"], "de": ["ganze Formen"],
                      "fr": ["formes entières"]},
     {"COLOR_WHOLE_SHAPES": True}, "nanos po celih oblikah (+ prave ploskve v drugih)", "a pass by whole shapes (+ real patches in others)", True),
    ("patches", {"sl": ["lisasta gradnja", "po lisah"], "en": ["built in patches", "in patches"], "de": ["in Flecken"], "fr": ["par taches"]},
     {"COLOR_WHOLE_SHAPES": False}, "nanos po lisah, kjer barva manjka (kot prej)", "a pass in patches where the colour is missing", True),
    ("connect", {"sl": ["poveži ploskve"], "en": ["connect the patches"], "de": ["Flächen verbinden"], "fr": ["relier les surfaces"]},
     {"COLOR_CONNECT_MM": 10.0}, "bližnje ploskve iste barve poveže v eno", "joins near patches of one paint into one", True),
    ("no_wait", {"sl": ["ne čakaj"], "en": ["don't wait", "do not wait"], "de": ["nicht warten"], "fr": ["sans attendre"]},
     {"COLOR_NO_WAIT_STOP_GAIN": 0.05, "COLOR_WET_MAX_SHARE": 0.9},
     "med sušenjem slika suhe dele že ob majhnem dobičku", "paints the dry parts while it dries, even for a small gain", True),
    ("patient", {"sl": ["potrpežljivo"], "en": ["patient", "patiently"], "de": ["geduldig"], "fr": ["patiemment"]},
     {"COLOR_NO_WAIT": False}, "vsak nanos se posuši in fotografira, preden gre naprej", "every pass dries and is photographed first", True),
    ("white_local", {"sl": ["lokalna bela", "bela lokalno"], "en": ["local white", "white stays local"], "de": ["Weiß nur lokal"], "fr": ["blanc local"]},
     {"COLOR_WHITE_MAX_SHARE": 0.12}, "bela le na majhnih mestih (ne mleči slike)", "white only in small places (no milky veil)", True),
    ("modulation", {"sl": ["toplo-hladna modulacija", "tople luči hladne sence", "modulacija"], "en": ["warm-cold modulation", "warm lights cool shadows", "modulation"],
                    "de": ["warme Lichter kühle Schatten", "Modulation"], "fr": ["lumières chaudes ombres froides", "modulation"]},
     {"COLOR_MODULATION": 5.0}, "Cézannova modulacija: luči toplejše, sence hladnejše", "Cézanne's modulation: warmer lights, cooler shadows", True),
    ("no_modulation", {"sl": ["brez modulacije"], "en": ["no modulation"], "de": ["keine Modulation"], "fr": ["sans modulation"]},
     {"COLOR_MODULATION": 0.0}, "barve luči in senc kot v predlogi", "lights and shadows as in the picture", True),
    ("layers", {"sl": ["gradnja v plasteh", "od zadaj naprej", "po plasteh"], "en": ["building in layers", "back to front", "in layers"], "de": ["von hinten nach vorne", "in Schichten"],
                "fr": ["de l'arrière vers l'avant", "par couches"]},
     {"COLOR_LAYERS": True}, "najprej ozadje, potem figura, potem celota", "the background first, then the figure, then the whole", True),
    ("as_before", {"sl": ["kot prej", "kot pred nadgradnjami"], "en": ["as before"], "de": ["wie vorher"], "fr": ["comme avant"]},
     {"COLOR_INFILL_STYLE": ("bands", "bands", "bands"), "COLOR_SHAPES": False, "COLOR_WHOLE_SHAPES": False, "FLOW_STROKES": False,
      "FLOW_SHAPE_CUT": False, "COLOR_LAYERS": False, "COLOR_SCREENS": False, "COLOR_KEY": False, "COLOR_SHAPE_KEYS": 0,
      "COLOR_PROTECT": False, "COLOR_CONNECT_MM": 0.0, "COLOR_FACE_LINES": False, "COLOR_FINISH_EDGES_WHERE": "all",
      "COLOR_EDGE_PASSES_MAX": 4, "COLOR_LIGHT_PASSES_MAX": 3},
     "kot pred nadgradnjami lika (stanje 23. 11.): barvne lise in pasovi, brez delov in oblik, brez poteze po obliki, brez plasti in ekranov; ostane le hitrejše sušenje",
     "as before the upgrades of the figure (state of 23 Nov): colour patches and bands, no parts or shapes, no strokes along the form, no layers or screens; only the faster drying stays", True),
    ("impressionist", {"sl": ["lisasta modulacija", "impresionistično", "impresionizem"], "en": ["modulation in patches", "impressionist", "impressionistic"], "de": ["impressionistisch"],
                       "fr": ["impressionniste"]},
     {"COLOR_INFILL_STYLE": ("bands", "voronoi", "voronoi"), "COLOR_SHAPES": False, "COLOR_WHOLE_SHAPES": False, "COLOR_CONNECT_MM": 0.0,
      "COLOR_MASK_SMOOTH_MM": (3.0, 1.5, 1.0), "COLOR_EDGE_PASSES_MAX": 0, "COLOR_DARK_TARGET": 55.0, "COLOR_CHROMA_BOOST": 1.15,
      "LEAF_TARGET_MM": 8.0, "LEAF_ASPECT": (1.5, 3.0)},
     "impresionizem (Muhovič): kratke geste in barvne lise druga ob drugi (točkovna gramatika, optično mešanje), odprte oblike brez risbe, svetle in čiste barve",
     "impressionism (Muhovič): short gestures and colour patches side by side (point grammar, optical mixing), open forms without drawing, light pure colours", True),
    ("expressive", {"sl": ["prevlada barve", "ekspresivno", "ekspresionizem"], "en": ["dominance of colour", "expressive", "expressionist"], "de": ["expressiv", "expressionistisch"],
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
     {"COLOR_UNDERPAINT": "tone", "COLOR_LAYER_INPAINT": False},
     "pod vsako obliko njena srednja vrednost v enem toplem zemeljskem tonu (imprimatura), razen luči: slika dobi vrednost, deli se povežejo",
     "under every shape its middle value in one warm earth tone (imprimatura), but for the lights: the picture gets its value, the parts join", True),
    ("volume", {"sl": ["volumen", "po obliki z volumnom"], "en": ["volume", "with volume"], "de": ["Volumen"], "fr": ["volume"]},
     {"COLOR_VOLUME": True},
     "volumen (Leonardo: relief je prvi cilj): poteze tečejo okoli oblike po normalah površine (DSINE), risba v zaključku je tvoja poteza Poteza2 z volumnom namesto zaznanih robov",
     "volume (Leonardo: relief is the first aim): strokes run round the form by the surface normals (DSINE); the finish's drawing is your Poteza2 stroke with volume instead of detected edges", True),
    ("width_by_plane", {"sl": ["širina po planu", "spredaj široko zadaj tanko"], "en": ["width by plane", "wide in front thin behind"],
                        "de": ["Breite nach Ebene"], "fr": ["largeur selon le plan"]},
     {"COLOR_VOLUME": True, "COLOR_LINE_WIDTH_BY_PLANE": True},
     "širina po planu: črte risbe spredaj krepke, zadaj tanke, po globinskih planih (cela oblika ena debelina); vključuje volumen",
     "width by plane: the drawing's lines bold in front, thin behind, by depth planes (a whole shape one width); includes volume", True),
    ("cmyk", {"sl": ["metoda cmyk", "cmyk", "procesne barve"], "en": ["cmyk method", "cmyk", "process colours"],
              "de": ["CMYK-Methode", "CMYK", "Prozessfarben"], "fr": ["méthode cmjn", "cmjn", "couleurs primaires d'impression"]},
     {"COLOR_ONLY_PAINTS": ("green", "red", "orange", "black"), "COLOR_GLAZES_ONLY": True, "COLOR_PREFER": ("glaze", "glaze", "glaze")},
     "metoda CMYK: le štiri prozorne procesne barve - cian (modro zelena 803), magenta, rumena in črna - plast čez plast kot pri tisku; brez belih in kritnih, papir je bela",
     "the CMYK method: only the four transparent process colours - cyan (blue-green 803), magenta, yellow and black - layer over layer as in printing; no whites or opaque paints, the paper is the white", True),
    ("ground_grisaille", {"sl": ["grizaj", "grisaille", "siva podslikava"], "en": ["grisaille", "grey underpainting"],
                          "de": ["Grisaille", "graue Untermalung"], "fr": ["grisaille", "sous-couche grise"]},
     {"COLOR_UNDERPAINT": "tone", "COLOR_UNDERPAINT_TONE": (0.0, 0.0), "COLOR_LAYER_INPAINT": False},
     "grisaille: tonska podslikava v sivi - vsaka oblika svoja srednja vrednost, brez barve; nato lazure čez",
     "grisaille: a tonal underpainting in grey - every shape its middle value, no colour; then glazes over it", True),
    ("ground_verdaccio", {"sl": ["verdaccio", "zelena podslikava"], "en": ["verdaccio", "green underpainting"],
                          "de": ["Verdaccio", "grüne Untermalung"], "fr": ["verdaccio", "sous-couche verte"]},
     {"COLOR_UNDERPAINT": "tone", "COLOR_UNDERPAINT_TONE": (130.0, 12.0), "COLOR_LAYER_INPAINT": False},
     "verdaccio: tonska podslikava v zelenkasto sivi (stara podslikava za kožo - toplo čez hladno-zeleno)",
     "verdaccio: a tonal underpainting in green-grey (the old underpainting for skin - warm over cool green)", True),
    ("ground_brunaille", {"sl": ["brunaille", "rjava podslikava"], "en": ["brunaille", "brown underpainting"],
                          "de": ["Brunaille", "braune Untermalung"], "fr": ["brunaille", "sous-couche brune"]},
     {"COLOR_UNDERPAINT": "tone", "COLOR_UNDERPAINT_TONE": (55.0, 18.0), "COLOR_LAYER_INPAINT": False},
     "brunaille: tonska podslikava v rjavi (z zdajšnjo paleto mešana iz rumene in magente; z zemljami bo boljša)",
     "brunaille: a tonal underpainting in brown (with the present palette mixed from yellow and magenta; better with earths)", True),
    ("ground_complement", {"sl": ["komplementarna podslikava"], "en": ["complementary underpainting"],
                           "de": ["komplementäre Untermalung"], "fr": ["sous-couche complémentaire"]},
     {"COLOR_UNDERPAINT": "complement", "COLOR_LAYER_INPAINT": False},
     "pod vsako obliko njena srednja vrednost v nasprotni barvi (Ittenov krog: rdečkasta pod zelenim, zelenkasta pod kožo), s krovnimi barvami, brez bele; nato lazure čez, da barva žari; figura brez bele podlage",
     "under every shape its middle value in the opposite colour (Itten's circle: reddish under green, greenish under skin), covering paints, no white; then glazes over it so the colour glows; no white underlayer for the figure", True),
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
    ("screens", {"sl": ["svetlostni ekrani", "ostri robovi spredaj"], "en": ["light screens", "crisp front edges"], "de": ["scharfe Vorderkanten"], "fr": ["bords nets devant"]},
     {"COLOR_SCREENS": True}, "gramatika svetlostnih ekranov: oster je le rob sprednjega plana", "only the front plane's edge is crisp", True),
    ("face", {"sl": ["žarišče na obrazu", "pogled na obraz"], "en": ["focal point on the face", "focus on the face"], "de": ["Blick aufs Gesicht"], "fr": ["regard sur le visage"]},
     {"COLOR_FOCUS_WEIGHT": (0.0, 2.0, 3.0)}, "obraz in močni kontrasti štejejo več", "the face and strong contrasts count more", True),
    ("preview_strokes", {"sl": ["predogled potez"], "en": ["stroke preview"], "de": ["Strichvorschau"], "fr": ["aperçu des traits"]},
     {"COLOR_PREVIEW_STROKES": True}, "predogled kaže trakove potez", "the preview shows the stroke ribbons", True),
    ("preview_patches", {"sl": ["predogled lis"], "en": ["patch preview"], "de": ["Fleckenvorschau"], "fr": ["aperçu des taches"]},
     {"COLOR_PREVIEW_STROKES": False}, "predogled kaže lise nanosa", "the preview shows the pass's patches", True),
    # (2026-12-01, user: watercolour, monochrome, duotone, the harmonies - from the lexicon: LAZURA, SLIKARSTVO 3a, BARVNI AKORD,
    # KOMPONIRANJE BARV 3 after Itten: the hues of a chord lie evenly round the colour circle, so the whole balances into grey)
    ("watercolour", {"sl": ["akvarel", "akvarelno", "same lazure"], "en": ["watercolour", "watercolor", "glazes only"],
                     "de": ["Aquarell", "nur Lasuren"], "fr": ["aquarelle", "glacis seulement"]},
     {"COLOR_GLAZES_ONLY": True, "COLOR_PREFER": ("glaze", "glaze", "glaze"), "COLOR_LIGHT_PASSES_MAX": 0, "COLOR_EDGE_PASSES_MAX": 1},
     "akvarel (leksikon: LAZURA - prosojne barve na bel papir, svetloba papirja kot notranja luč): same lazure, brez belih in kritnih barv; luči so papir, ki ostane prazen",
     "watercolour: transparent glazes only on white paper, the paper's light shines through - no whites, no opaque paints; the lights are the paper left bare", True),
    ("greys", {"sl": ["tonsko slikarstvo", "v sivinah"], "en": ["tonal painting", "in greys"],
                   "de": ["Grisaille", "Tonmalerei", "in Grautönen"], "fr": ["grisaille", "peinture tonale", "en gris"]},
     {"COLOR_HARMONY": "grey"},
     "tonsko slikarstvo / grizaj (leksikon: SLIKARSTVO 3a - svetlo-temno je temeljno sredstvo, barva le spremljava; predloga za lazurno slikanje): samo vrednosti, brez barve",
     "tonal painting / grisaille: the values only, colour left out (the base for glazing)", True),
    ("monochrome", {"sl": ["monokromno", "enobarvno", "monokromija"], "en": ["monochrome", "monochromatic"],
                    "de": ["monochrom", "einfarbig"], "fr": ["monochrome"]},
     {"COLOR_HARMONY": "mono"},
     "monokromno: vse v enem barvnem tonu (predloge ali izbranem, npr. »v modri«), vrednosti ostanejo",
     "monochrome: all in one hue (the picture's leading one or a chosen one, e.g. 'in blue'), the values stay", True),
    ("duotone", {"sl": ["duotone", "dvobarvno", "dvotonsko"], "en": ["duotone", "two-tone"], "de": ["Duoton", "zweifarbig"],
                 "fr": ["bichromie", "duotone", "bicolore"]},
     {"COLOR_HARMONY": "duo"},
     "dvobarvno: temne vrednosti v enem barvnem tonu, svetle v drugem (privzeto v komplementu)",
     "duotone: the darks in one hue, the lights in another (by default its complement)", True),
    ("chord_complement", {"sl": ["komplementarna harmonija", "diada", "komplementarni akord"],
                          "en": ["complementary harmony", "dyad", "complementary chord"],
                          "de": ["Komplementärharmonie", "Zweiklang", "Komplementärakkord"],
                          "fr": ["harmonie complémentaire", "dyade", "accord complémentaire"]},
     {"COLOR_HARMONY": "complement"},
     "diadični akord (Itten): dve komplementarni barvi, ki se izravnata v nekromatično - vsaka barva predloge k bližnji od obeh",
     "dyad (Itten): two complementary colours that balance into grey - every colour of the picture moves to the nearer one", True),
    ("chord_split", {"sl": ["razcepljena komplementarna", "razcepljeni komplement"], "en": ["split complementary"],
                     "de": ["geteilte Komplementärfarben"], "fr": ["complémentaires adjacentes", "complémentaire divisée"]},
     {"COLOR_HARMONY": "split"},
     "enakokraka triada (Itten): ena barva in sosedi njenega komplementa",
     "isosceles triad (Itten): one colour and the two neighbours of its complement", True),
    ("chord_triad", {"sl": ["triada", "triadični akord", "triadna harmonija"], "en": ["triad", "triadic harmony"],
                     "de": ["Dreiklang", "Triade"], "fr": ["triade", "harmonie triadique"]},
     {"COLOR_HARMONY": "triad"},
     "triadični akord (Itten): tri barve v enakostraničnem trikotniku (npr. primarne)",
     "triad (Itten): three colours in an equilateral triangle (e.g. the primaries)", True),
    ("chord_tetrad", {"sl": ["tetrada", "tetradični akord"], "en": ["tetrad", "tetradic harmony", "square harmony"],
                      "de": ["Vierklang", "Tetrade"], "fr": ["tétrade", "harmonie tétradique"]},
     {"COLOR_HARMONY": "tetrad"},
     "tetradični akord (Itten): dva komplementarna para v kvadratu",
     "tetrad (Itten): two complementary pairs in a square", True),
    ("chord_analog", {"sl": ["analogna harmonija", "sosednje barve"], "en": ["analogous harmony", "analogous colours"],
                      "de": ["analoge Harmonie", "Nachbarfarben"], "fr": ["harmonie analogue", "couleurs voisines"]},
     {"COLOR_HARMONY": "analog"},
     "analogna harmonija (Graves: harmonija = podobni elementi): sosednje barve v krogu, mirno in povezano",
     "analogous harmony (Graves: harmony = similar elements): neighbouring hues, calm and joined", True),
    ("chord_none", {"sl": ["barve kot v predlogi", "brez akorda"], "en": ["colours as in the picture", "no chord"],
                    "de": ["Farben wie im Bild"], "fr": ["couleurs comme dans l'image"]},
     {"COLOR_HARMONY": None}, "barve predloge, brez akorda (kot doslej)", "the picture's own colours, no chord (as before)", True),
    ("hue_red", {"sl": ["v rdeči"], "en": ["in red"], "de": ["in Rot"], "fr": ["en rouge"]}, {"COLOR_HARMONY_HUE": 30.0},
     "akord se začne v rdeči", "the chord starts in red", True),
    ("hue_orange", {"sl": ["v oranžni"], "en": ["in orange"], "de": ["in Orange"], "fr": ["en orange"]}, {"COLOR_HARMONY_HUE": 60.0},
     "akord se začne v oranžni", "the chord starts in orange", True),
    ("hue_yellow", {"sl": ["v rumeni"], "en": ["in yellow"], "de": ["in Gelb"], "fr": ["en jaune"]}, {"COLOR_HARMONY_HUE": 90.0},
     "akord se začne v rumeni", "the chord starts in yellow", True),
    ("hue_green", {"sl": ["v zeleni"], "en": ["in green"], "de": ["in Grün"], "fr": ["en vert"]}, {"COLOR_HARMONY_HUE": 150.0},
     "akord se začne v zeleni", "the chord starts in green", True),
    ("hue_blue", {"sl": ["v modri"], "en": ["in blue"], "de": ["in Blau"], "fr": ["en bleu"]}, {"COLOR_HARMONY_HUE": 265.0},
     "akord se začne v modri (kobalt)", "the chord starts in (cobalt) blue", True),
    ("hue_violet", {"sl": ["v vijolični"], "en": ["in violet"], "de": ["in Violett"], "fr": ["en violet"]}, {"COLOR_HARMONY_HUE": 310.0},
     "akord se začne v vijolični", "the chord starts in violet", True),
    ("far_form", {"sl": ["zadaj po obliki"], "en": ["far by its form"], "de": ["hinten nach der Form"], "fr": ["le fond selon sa forme"]},
     {"FLOW_FAR_MODE": "form"}, "daljni plani po lastni obliki (nebo po oblakih, hribi navzdol po pobočju)",
     "far planes by their own form (sky by its clouds, hills down the slope)", False),
    ("far_flat", {"sl": ["zadaj vodoravno"], "en": ["far horizontal"], "de": ["hinten waagrecht"], "fr": ["le fond horizontal"]},
     {"FLOW_FAR_MODE": "horizontal"}, "daljni plani vodoravno", "far planes horizontal", False),
    # (2026-12-06) a DRAWING in colour, stroke by stroke (risba_barve.py; eva_portret.py for a drawing in strokes)
    ("drawing_tutti", {"sl": ["tutti frutti", "naključne barve"], "en": ["tutti frutti", "random colours"],
                       "de": ["Tutti Frutti", "zufällige Farben"], "fr": ["tutti frutti", "couleurs au hasard"]},
     {"RISBA_BARVANJE": "tutti"}, "risba: vsaka poteza dobi naključno barvo palete; stroj slika barvo za barvo, vmes umije čopič",
     "a drawing: every stroke gets a random paint of the palette; painted colour by colour, the brush washed in between", True),
    ("drawing_space", {"sl": ["barvna perspektiva", "barvni prostor"], "en": ["colour perspective", "colour space"],
                       "de": ["Farbperspektive", "Farbraum"], "fr": ["perspective chromatique", "espace coloré"]},
     {"RISBA_BARVANJE": "prostor"}, "risba: prodorne barve (tople, temne) spredaj, umikajoče (hladne, svetle) zadaj - Itten, Leonardova modrikasta daljava",
     "a drawing: advancing paints (warm, dark) near, receding ones (cold, light) far - Itten, Leonardo's bluish distance", True),
    ("drawing_complement", {"sl": ["komplementarna risba"], "en": ["complementary drawing"],
                            "de": ["komplementäre Zeichnung"], "fr": ["dessin complémentaire"]},
     {"RISBA_BARVANJE": "komplement"}, "risba: obrisi (najmočnejše poteze) v eni barvi, šrafura in detajl v komplementarni",
     "a drawing: the contours (the strongest strokes) in one paint, hatching and detail in its complement", True),
    ("drawing_opaque", {"sl": ["risba s pokrivnimi", "s pokrivnimi", "pokrivne barve"], "en": ["drawing in opaque paints", "opaque paints"],
                        "de": ["deckende Farben"], "fr": ["couleurs couvrantes"]},
     {"RISBA_VRSTA": "opaque"}, "risba iz pokrivnih barv (sprednja vrsta posodic)", "a drawing from the opaque paints (front row of cups)", True),
    ("drawing_glazes", {"sl": ["risba z lazurami", "z lazurami", "prozorne barve"], "en": ["drawing in glazes", "transparent paints"],
                        "de": ["lasierende Farben"], "fr": ["couleurs transparentes"]},
     {"RISBA_VRSTA": "transparent"}, "risba iz prozornih barv, lazur (zadnja vrsta posodic)", "a drawing from the glazes (back row of cups)", True),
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
