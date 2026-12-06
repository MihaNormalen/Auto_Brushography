# Slovarček čopičografa / Brushographer's words / Wörter / Mots

Uporaba: `python color_paint.py paint N --nacin "okrepi plane, risba spredaj"` ali izrazi v `ko/nacin.txt`.
Izraz deluje v kateremkoli od štirih jezikov, z ali brez šumnikov.

## okrepi plane

- **SL:** okrepi plane · okrepi prostor
- **EN:** strengthen the planes · stronger planes
- **DE:** Ebenen verstärken · Pläne verstärken
- **FR:** renforcer les plans
- *barvni prostorski ključ: bližnji plani čistejši in toplejši, daljni zasivljeni, hladnejši in malo svetlejši (Muhovič, PROSTORSKI KLJUČI e; zračna perspektiva)*
- *colour depth key: near planes purer and warmer, far planes greyer, cooler and a little lighter*
- nastavitve: `COLOR_PLANE_KEY = 0.6`

## obrni plane

- **SL:** obrni plane
- **EN:** invert the planes
- **DE:** Ebenen umkehren
- **FR:** inverser les plans
- *isti ključ obrnjen: spredaj svetlo in hladno, globlje vse bolj intenzivno (štejejo razlike, ne smer)*
- *the same key inverted: the front light and cool, the depth ever more intense (differences count, not the direction)*
- nastavitve: `COLOR_PLANE_KEY_INVERT = True`

## plani kot v predlogi

- **SL:** plani kot v predlogi
- **EN:** planes as in the picture
- **DE:** Ebenen wie im Bild
- **FR:** plans comme dans l'image
- *brez barvnega ključa: barve plan kot v predlogi*
- *no colour depth key: the picture's own colours*
- nastavitve: `COLOR_PLANE_KEY = 0.0`

## risba spredaj

- **SL:** risba spredaj · risba v sprednjem planu
- **EN:** drawing in front · lines in front
- **DE:** Zeichnung vorne
- **FR:** dessin au premier plan · dessin devant
- *risba (robovi v zaključku) samo v bližnjih planih; daleč ostanejo obrisi odprti (ključ ostrine)*
- *the drawing (the finish's edges) only in the near planes; far away the outlines stay open (the sharpness key)*
- nastavitve: `COLOR_FINISH_EDGES_WHERE = near`

## risba povsod

- **SL:** risba povsod
- **EN:** drawing everywhere · lines everywhere
- **DE:** Zeichnung überall
- **FR:** dessin partout
- *risba povsod (kot doslej)*
- *the drawing everywhere (as before)*
- nastavitve: `COLOR_FINISH_EDGES_WHERE = all`

## brez risbe

- **SL:** brez risbe
- **EN:** no drawing · no lines
- **DE:** keine Zeichnung
- **FR:** sans dessin
- *v zaključku nobenih robov*
- *no edges in the finish*
- nastavitve: `COLOR_EDGE_PASSES_MAX = 0`

## široka poteza

- **SL:** široka poteza · široko · široke poteze
- **EN:** broad stroke · broad · broad strokes
- **DE:** breit · breite Striche
- **FR:** large · touches larges
- *široke, kratke poteze, kolikor čopič zmore; smer iz kart je le vodilo*
- *broad, short strokes, as wide as the brush goes*
- nastavitve: `LEAF_TARGET_MM = 14.0`, `LEAF_WIDTH_MM = (5.0, 18.0)`, `LEAF_ASPECT = (2.5, 5.0)`, `LEAF_VEIN_VARIETY = 0.1`, `FLOW_DEPTH_SIZE = False`

## drobna poteza

- **SL:** drobna poteza · drobno · drobne poteze
- **EN:** fine stroke · fine · fine strokes
- **DE:** fein · feine Striche
- **FR:** fin · touches fines
- *drobnejše, daljše poteze*
- *finer, longer strokes*
- nastavitve: `LEAF_TARGET_MM = 8.0`, `LEAF_WIDTH_MM = (3.0, 10.0)`, `LEAF_ASPECT = (4.0, 10.0)`, `LEAF_VEIN_VARIETY = 0.4`

## po celih oblikah

- **SL:** po celih oblikah · cele oblike
- **EN:** whole shapes · by whole shapes
- **DE:** ganze Formen
- **FR:** formes entières
- *nanos po celih oblikah (+ prave ploskve v drugih)*
- *a pass by whole shapes (+ real patches in others)*
- nastavitve: `COLOR_WHOLE_SHAPES = True`

## lisasta gradnja

- **SL:** lisasta gradnja · po lisah
- **EN:** built in patches · in patches
- **DE:** in Flecken
- **FR:** par taches
- *nanos po lisah, kjer barva manjka (kot prej)*
- *a pass in patches where the colour is missing*
- nastavitve: `COLOR_WHOLE_SHAPES = False`

## poveži ploskve

- **SL:** poveži ploskve
- **EN:** connect the patches
- **DE:** Flächen verbinden
- **FR:** relier les surfaces
- *bližnje ploskve iste barve poveže v eno*
- *joins near patches of one paint into one*
- nastavitve: `COLOR_CONNECT_MM = 10.0`

## ne čakaj

- **SL:** ne čakaj
- **EN:** don't wait · do not wait
- **DE:** nicht warten
- **FR:** sans attendre
- *med sušenjem slika suhe dele že ob majhnem dobičku*
- *paints the dry parts while it dries, even for a small gain*
- nastavitve: `COLOR_NO_WAIT_STOP_GAIN = 0.05`, `COLOR_WET_MAX_SHARE = 0.9`

## potrpežljivo

- **SL:** potrpežljivo
- **EN:** patient · patiently
- **DE:** geduldig
- **FR:** patiemment
- *vsak nanos se posuši in fotografira, preden gre naprej*
- *every pass dries and is photographed first*
- nastavitve: `COLOR_NO_WAIT = False`

## lokalna bela

- **SL:** lokalna bela · bela lokalno
- **EN:** local white · white stays local
- **DE:** Weiß nur lokal
- **FR:** blanc local
- *bela le na majhnih mestih (ne mleči slike)*
- *white only in small places (no milky veil)*
- nastavitve: `COLOR_WHITE_MAX_SHARE = 0.12`

## toplo-hladna modulacija

- **SL:** toplo-hladna modulacija · tople luči hladne sence · modulacija
- **EN:** warm-cold modulation · warm lights cool shadows · modulation
- **DE:** warme Lichter kühle Schatten · Modulation
- **FR:** lumières chaudes ombres froides · modulation
- *Cézannova modulacija: luči toplejše, sence hladnejše*
- *Cézanne's modulation: warmer lights, cooler shadows*
- nastavitve: `COLOR_MODULATION = 5.0`

## brez modulacije

- **SL:** brez modulacije
- **EN:** no modulation
- **DE:** keine Modulation
- **FR:** sans modulation
- *barve luči in senc kot v predlogi*
- *lights and shadows as in the picture*
- nastavitve: `COLOR_MODULATION = 0.0`

## gradnja v plasteh

- **SL:** gradnja v plasteh · od zadaj naprej · po plasteh
- **EN:** building in layers · back to front · in layers
- **DE:** von hinten nach vorne · in Schichten
- **FR:** de l'arrière vers l'avant · par couches
- *najprej ozadje, potem figura, potem celota*
- *the background first, then the figure, then the whole*
- nastavitve: `COLOR_LAYERS = True`

## kot prej

- **SL:** kot prej · kot pred nadgradnjami
- **EN:** as before
- **DE:** wie vorher
- **FR:** comme avant
- *kot pred nadgradnjami lika (stanje 23. 11.): barvne lise in pasovi, brez delov in oblik, brez poteze po obliki, brez plasti in ekranov; ostane le hitrejše sušenje*
- *as before the upgrades of the figure (state of 23 Nov): colour patches and bands, no parts or shapes, no strokes along the form, no layers or screens; only the faster drying stays*
- nastavitve: `COLOR_INFILL_STYLE = ('bands', 'bands', 'bands')`, `COLOR_SHAPES = False`, `COLOR_WHOLE_SHAPES = False`, `FLOW_STROKES = False`, `FLOW_SHAPE_CUT = False`, `COLOR_LAYERS = False`, `COLOR_SCREENS = False`, `COLOR_KEY = False`, `COLOR_SHAPE_KEYS = 0`, `COLOR_PROTECT = False`, `COLOR_CONNECT_MM = 0.0`, `COLOR_FACE_LINES = False`, `COLOR_FINISH_EDGES_WHERE = all`, `COLOR_EDGE_PASSES_MAX = 4`, `COLOR_LIGHT_PASSES_MAX = 3`

## lisasta modulacija

- **SL:** lisasta modulacija · impresionistično · impresionizem
- **EN:** modulation in patches · impressionist · impressionistic
- **DE:** impressionistisch
- **FR:** impressionniste
- *impresionizem (Muhovič): kratke geste in barvne lise druga ob drugi (točkovna gramatika, optično mešanje), odprte oblike brez risbe, svetle in čiste barve*
- *impressionism (Muhovič): short gestures and colour patches side by side (point grammar, optical mixing), open forms without drawing, light pure colours*
- nastavitve: `COLOR_INFILL_STYLE = ('bands', 'voronoi', 'voronoi')`, `COLOR_SHAPES = False`, `COLOR_WHOLE_SHAPES = False`, `COLOR_CONNECT_MM = 0.0`, `COLOR_MASK_SMOOTH_MM = (3.0, 1.5, 1.0)`, `COLOR_EDGE_PASSES_MAX = 0`, `COLOR_DARK_TARGET = 55.0`, `COLOR_CHROMA_BOOST = 1.15`, `LEAF_TARGET_MM = 8.0`, `LEAF_ASPECT = (1.5, 3.0)`

## prevlada barve

- **SL:** prevlada barve · ekspresivno · ekspresionizem
- **EN:** dominance of colour · expressive · expressionist
- **DE:** expressiv · expressionistisch
- **FR:** expressif · expressionniste
- *ekspresionizem (Muhovič): močne čiste barve, veliki kontrasti, redukcija na bistveno - barve ×1,4, močan topel-hladen kontrast, barva pred vrednostjo, kritne barve, dolge široke poteze z gesto, krepki obrisi, konča prej*
- *expressionism (Muhovič): strong pure colours, big contrasts, reduction to the essential - colours ×1.4, strong warm-cool contrast, colour before value, opaque paints, long broad gestural strokes, bold outlines, stops earlier*
- nastavitve: `COLOR_CHROMA_BOOST = 1.4`, `COLOR_MODULATION = 10.0`, `COLOR_LIGHTNESS_WEIGHT = (1.2, 1.0, 0.8)`, `COLOR_PREFER = ('opaque', 'opaque', 'glaze')`, `LEAF_TARGET_MM = 18.0`, `LEAF_WIDTH_MM = (6.0, 20.0)`, `LEAF_ASPECT = (3.0, 7.0)`, `LEAF_VEIN_VARIETY = 0.5`, `FLOW_MAX_LEN_MM = 130.0`, `FLOW_MAX_BEND_COS = 0.6`, `COLOR_FINISH_EDGES_WHERE = all`, `COLOR_EDGE_PASSES_MAX = 3`, `COLOR_EDGE_REAL_LINES = False`, `COLOR_STOP_GAIN = 0.4`

## mokro v mokro

- **SL:** mokro v mokro
- **EN:** wet in wet · wet-on-wet
- **DE:** nass in nass
- **FR:** mouillé sur mouillé · humide sur humide
- *mokro v mokro: nanosi namerno gredo v še mokro barvo (do 4-6 zapored brez čakanja), barve se zlijejo na listu; nato kratko sušenje brez preverjanja*
- *wet in wet: passes go into the still wet paint on purpose (4-6 in a row without waiting), the colours merge on the sheet; then a short drying without the check*
- nastavitve: `COLOR_WET_IN_WET = True`, `COLOR_AVOID_WET = False`, `COLOR_NO_WAIT_CHAIN = 4`, `COLOR_NO_WAIT_CHAIN_MAX = 6`, `COLOR_WET_MAX_SHARE = 1.0`, `COLOR_NO_WAIT_GAP_MM = 0.0`, `COLOR_DRY_MIN = 12.0`, `COLOR_DRY_CHECK_MIN = 0.0`

## sfumato

- **SL:** sfumato · zabrisano
- **EN:** sfumato · smoky
- **DE:** Sfumato
- **FR:** sfumato · estompé
- *sfumato (Leonardo; Muhovič: modelacija + zračna perspektiva, na grizaju v umbri do 30 tankih lazur): mehki, dimni prehodi - brez ostrih robov in ekranov, zglajene ploskve, brez risbe, same lazure (s »podslikavo v tonu« v umbri, ko bo zgrajena)*
- *sfumato (Leonardo): soft, smoky transitions without hard outlines - no crisp edges or screens, smoother areas, no drawing, glazes only*
- nastavitve: `COLOR_CRISP_EDGES = False`, `COLOR_SCREENS = False`, `COLOR_MASK_SMOOTH_MM = (6.0, 4.0, 3.0)`, `COLOR_EDGE_PASSES_MAX = 0`, `COLOR_PREFER = ('glaze', 'glaze', 'glaze')`

## chiaroscuro

- **SL:** chiaroscuro · svetlo-temno · svetlo temno
- **EN:** chiaroscuro
- **DE:** Helldunkel · Chiaroscuro
- **FR:** clair-obscur · chiaroscuro
- *chiaro-scuro (Muhovič): mase svetlega in temnega so pomembnejše od natančnega obrisa - vrednost pred barvo, globlje teme, ki ostanejo temne, večje mase, malo risbe, več poudarkov luči, bela lokalno*
- *chiaroscuro (Muhovič): the masses of light and dark matter more than the exact outline - value before colour, deeper darks, bigger masses, little drawing, more light accents, white kept local*
- nastavitve: `COLOR_LIGHTNESS_WEIGHT = (3.0, 2.5, 2.0)`, `COLOR_REACHABLE_MAX_LIFT = 0.0`, `COLOR_DARK_TARGET = 32.0`, `COLOR_LIGHTS_DL = 4.0`, `COLOR_LIGHT_PASSES_MAX = 2`, `COLOR_WHITE_MAX_SHARE = 0.12`, `COLOR_MASK_SMOOTH_MM = (5.0, 3.0, 2.0)`, `COLOR_EDGE_PASSES_MAX = 1`

## tenebrizem

- **SL:** tenebrizem
- **EN:** tenebrism
- **DE:** Tenebrismus
- **FR:** ténébrisme
- *tenebrizem (skrajni chiaro-scuro): temne figure, diskretno osvetljene iz enega vira - zelo globoke teme, luči redke in lokalne, brez risbe*
- *tenebrism (extreme chiaroscuro): dark figures lit discreetly from one source - very deep darks, rare local lights, no drawing*
- nastavitve: `COLOR_LIGHTNESS_WEIGHT = (3.5, 3.0, 2.5)`, `COLOR_REACHABLE_MAX_LIFT = 0.0`, `COLOR_DARK_TARGET = 24.0`, `COLOR_WHITE_MAX_SHARE = 0.08`, `COLOR_LIGHTS_DL = 3.0`, `COLOR_LIGHT_PASSES_MAX = 2`, `COLOR_MASK_SMOOTH_MM = (6.0, 4.0, 2.5)`, `COLOR_EDGE_PASSES_MAX = 0`

## alla prima

- **SL:** alla prima · naravnost
- **EN:** alla prima · direct painting
- **DE:** alla prima · Primamalerei
- **FR:** alla prima · premier jet
- *alla prima (Muhovič): neposredno na nepodslikano podlago, brez risbe in lazur - kritne barve, brez plasti in podslikave, mokro v mokro*
- *alla prima (Muhovič): directly on an un-underpainted ground, without drawing and glazes - opaque paints, no layers or underpainting, wet in wet*
- nastavitve: `COLOR_PREFER = ('opaque', 'opaque', 'opaque')`, `COLOR_UNDERPAINT = None`, `COLOR_EDGE_PASSES_MAX = 0`, `COLOR_WET_IN_WET = True`, `COLOR_AVOID_WET = False`, `COLOR_LAYERS = False`, `COLOR_NO_WAIT_CHAIN = 4`, `COLOR_WET_MAX_SHARE = 1.0`

## podslikava v tonu

- **SL:** podslikava v tonu · tonska podslikava
- **EN:** toned ground · imprimatura
- **DE:** getönter Grund · Imprimitur
- **FR:** fond teinté · imprimature
- *pod vsako obliko njena srednja vrednost v enem toplem zemeljskem tonu (imprimatura), razen luči: slika dobi vrednost, deli se povežejo*
- *under every shape its middle value in one warm earth tone (imprimatura), but for the lights: the picture gets its value, the parts join*
- nastavitve: `COLOR_UNDERPAINT = tone`, `COLOR_LAYER_INPAINT = False`

## volumen

- **SL:** volumen · po obliki z volumnom
- **EN:** volume · with volume
- **DE:** Volumen
- **FR:** volume
- *volumen (Leonardo: relief je prvi cilj): poteze tečejo okoli oblike po normalah površine (DSINE), risba v zaključku je tvoja poteza Poteza2 z volumnom namesto zaznanih robov*
- *volume (Leonardo: relief is the first aim): strokes run round the form by the surface normals (DSINE); the finish's drawing is your Poteza2 stroke with volume instead of detected edges*
- nastavitve: `COLOR_VOLUME = True`

## širina po planu

- **SL:** širina po planu · spredaj široko zadaj tanko
- **EN:** width by plane · wide in front thin behind
- **DE:** Breite nach Ebene
- **FR:** largeur selon le plan
- *širina po planu: črte risbe spredaj krepke, zadaj tanke, po globinskih planih (cela oblika ena debelina); vključuje volumen*
- *width by plane: the drawing's lines bold in front, thin behind, by depth planes (a whole shape one width); includes volume*
- nastavitve: `COLOR_VOLUME = True`, `COLOR_LINE_WIDTH_BY_PLANE = True`

## metoda cmyk

- **SL:** metoda cmyk · cmyk · procesne barve
- **EN:** cmyk method · cmyk · process colours
- **DE:** CMYK-Methode · CMYK · Prozessfarben
- **FR:** méthode cmjn · cmjn · couleurs primaires d'impression
- *metoda CMYK: le štiri prozorne procesne barve - cian (modro zelena 803), magenta, rumena in črna - plast čez plast kot pri tisku; brez belih in kritnih, papir je bela*
- *the CMYK method: only the four transparent process colours - cyan (blue-green 803), magenta, yellow and black - layer over layer as in printing; no whites or opaque paints, the paper is the white*
- nastavitve: `COLOR_ONLY_PAINTS = ('green', 'red', 'orange', 'black')`, `COLOR_GLAZES_ONLY = True`, `COLOR_PREFER = ('glaze', 'glaze', 'glaze')`

## grizaj

- **SL:** grizaj · grisaille · siva podslikava
- **EN:** grisaille · grey underpainting
- **DE:** Grisaille · graue Untermalung
- **FR:** grisaille · sous-couche grise
- *grisaille: tonska podslikava v sivi - vsaka oblika svoja srednja vrednost, brez barve; nato lazure čez*
- *grisaille: a tonal underpainting in grey - every shape its middle value, no colour; then glazes over it*
- nastavitve: `COLOR_UNDERPAINT = tone`, `COLOR_UNDERPAINT_TONE = (0.0, 0.0)`, `COLOR_LAYER_INPAINT = False`

## verdaccio

- **SL:** verdaccio · zelena podslikava
- **EN:** verdaccio · green underpainting
- **DE:** Verdaccio · grüne Untermalung
- **FR:** verdaccio · sous-couche verte
- *verdaccio: tonska podslikava v zelenkasto sivi (stara podslikava za kožo - toplo čez hladno-zeleno)*
- *verdaccio: a tonal underpainting in green-grey (the old underpainting for skin - warm over cool green)*
- nastavitve: `COLOR_UNDERPAINT = tone`, `COLOR_UNDERPAINT_TONE = (130.0, 12.0)`, `COLOR_LAYER_INPAINT = False`

## brunaille

- **SL:** brunaille · rjava podslikava
- **EN:** brunaille · brown underpainting
- **DE:** Brunaille · braune Untermalung
- **FR:** brunaille · sous-couche brune
- *brunaille: tonska podslikava v rjavi (z zdajšnjo paleto mešana iz rumene in magente; z zemljami bo boljša)*
- *brunaille: a tonal underpainting in brown (with the present palette mixed from yellow and magenta; better with earths)*
- nastavitve: `COLOR_UNDERPAINT = tone`, `COLOR_UNDERPAINT_TONE = (55.0, 18.0)`, `COLOR_LAYER_INPAINT = False`

## komplementarna podslikava

- **SL:** komplementarna podslikava
- **EN:** complementary underpainting
- **DE:** komplementäre Untermalung
- **FR:** sous-couche complémentaire
- *pod vsako obliko njena srednja vrednost v nasprotni barvi (Ittenov krog: rdečkasta pod zelenim, zelenkasta pod kožo), s krovnimi barvami, brez bele; nato lazure čez, da barva žari; figura brez bele podlage*
- *under every shape its middle value in the opposite colour (Itten's circle: reddish under green, greenish under skin), covering paints, no white; then glazes over it so the colour glows; no white underlayer for the figure*
- nastavitve: `COLOR_UNDERPAINT = complement`, `COLOR_LAYER_INPAINT = False`

## podslikava v tonu in komplementarna  *(še ni v stroju)*

- **SL:** podslikava v tonu in komplementarna
- **EN:** toned and complementary ground
- **DE:** getönter und komplementärer Grund
- **FR:** fond teinté et complémentaire
- *najprej ton čez vse, nato komplementarno po delih*
- *first the tone over all, then the complements by parts*
- nastavitve: `COLOR_UNDERPAINT = both`

## brez podslikave

- **SL:** brez podslikave
- **EN:** no underpainting
- **DE:** ohne Untermalung
- **FR:** sans sous-couche
- *brez podslikave (kot doslej)*
- *no underpainting (as before)*
- nastavitve: `COLOR_UNDERPAINT = None`

## z vslikavanjem

- **SL:** z vslikavanjem · vslikavanje
- **EN:** with inpainting · inpainting
- **DE:** mit Inpainting · Inpainting
- **FR:** avec inpainting · inpainting
- *po plasteh, ozadje pod figuro vslikano (prostor teče za njo)*
- *in layers, the background under the figure inpainted (the space runs behind her)*
- nastavitve: `COLOR_LAYERS = True`, `COLOR_LAYER_INPAINT = True`

## brez vslikavanja

- **SL:** brez vslikavanja
- **EN:** without inpainting · no inpainting
- **DE:** ohne Inpainting
- **FR:** sans inpainting
- *po plasteh, ozadje le okrog figure; pod figuro papir do plasti figure*
- *in layers, the background only round the figure; under it the paper waits for the figure*
- nastavitve: `COLOR_LAYERS = True`, `COLOR_LAYER_INPAINT = False`

## vse naenkrat

- **SL:** vse naenkrat
- **EN:** all at once
- **DE:** alles auf einmal
- **FR:** tout à la fois
- *cela slika hkrati, brez plasti*
- *the whole picture at once, no layers*
- nastavitve: `COLOR_LAYERS = False`

## svetlostni ekrani

- **SL:** svetlostni ekrani · ostri robovi spredaj
- **EN:** light screens · crisp front edges
- **DE:** scharfe Vorderkanten
- **FR:** bords nets devant
- *gramatika svetlostnih ekranov: oster je le rob sprednjega plana*
- *only the front plane's edge is crisp*
- nastavitve: `COLOR_SCREENS = True`

## žarišče na obrazu

- **SL:** žarišče na obrazu · pogled na obraz
- **EN:** focal point on the face · focus on the face
- **DE:** Blick aufs Gesicht
- **FR:** regard sur le visage
- *obraz in močni kontrasti štejejo več*
- *the face and strong contrasts count more*
- nastavitve: `COLOR_FOCUS_WEIGHT = (0.0, 2.0, 3.0)`

## predogled potez

- **SL:** predogled potez
- **EN:** stroke preview
- **DE:** Strichvorschau
- **FR:** aperçu des traits
- *predogled kaže trakove potez*
- *the preview shows the stroke ribbons*
- nastavitve: `COLOR_PREVIEW_STROKES = True`

## predogled lis

- **SL:** predogled lis
- **EN:** patch preview
- **DE:** Fleckenvorschau
- **FR:** aperçu des taches
- *predogled kaže lise nanosa*
- *the preview shows the pass's patches*
- nastavitve: `COLOR_PREVIEW_STROKES = False`

## akvarel

- **SL:** akvarel · akvarelno · same lazure
- **EN:** watercolour · watercolor · glazes only
- **DE:** Aquarell · nur Lasuren
- **FR:** aquarelle · glacis seulement
- *akvarel (leksikon: LAZURA - prosojne barve na bel papir, svetloba papirja kot notranja luč): same lazure, brez belih in kritnih barv; luči so papir, ki ostane prazen*
- *watercolour: transparent glazes only on white paper, the paper's light shines through - no whites, no opaque paints; the lights are the paper left bare*
- nastavitve: `COLOR_GLAZES_ONLY = True`, `COLOR_PREFER = ('glaze', 'glaze', 'glaze')`, `COLOR_LIGHT_PASSES_MAX = 0`, `COLOR_EDGE_PASSES_MAX = 1`

## tonsko slikarstvo

- **SL:** tonsko slikarstvo · v sivinah
- **EN:** tonal painting · in greys
- **DE:** Grisaille · Tonmalerei · in Grautönen
- **FR:** grisaille · peinture tonale · en gris
- *tonsko slikarstvo / grizaj (leksikon: SLIKARSTVO 3a - svetlo-temno je temeljno sredstvo, barva le spremljava; predloga za lazurno slikanje): samo vrednosti, brez barve*
- *tonal painting / grisaille: the values only, colour left out (the base for glazing)*
- nastavitve: `COLOR_HARMONY = grey`

## monokromno

- **SL:** monokromno · enobarvno · monokromija
- **EN:** monochrome · monochromatic
- **DE:** monochrom · einfarbig
- **FR:** monochrome
- *monokromno: vse v enem barvnem tonu (predloge ali izbranem, npr. »v modri«), vrednosti ostanejo*
- *monochrome: all in one hue (the picture's leading one or a chosen one, e.g. 'in blue'), the values stay*
- nastavitve: `COLOR_HARMONY = mono`

## duotone

- **SL:** duotone · dvobarvno · dvotonsko
- **EN:** duotone · two-tone
- **DE:** Duoton · zweifarbig
- **FR:** bichromie · duotone · bicolore
- *dvobarvno: temne vrednosti v enem barvnem tonu, svetle v drugem (privzeto v komplementu)*
- *duotone: the darks in one hue, the lights in another (by default its complement)*
- nastavitve: `COLOR_HARMONY = duo`

## komplementarna harmonija

- **SL:** komplementarna harmonija · diada · komplementarni akord
- **EN:** complementary harmony · dyad · complementary chord
- **DE:** Komplementärharmonie · Zweiklang · Komplementärakkord
- **FR:** harmonie complémentaire · dyade · accord complémentaire
- *diadični akord (Itten): dve komplementarni barvi, ki se izravnata v nekromatično - vsaka barva predloge k bližnji od obeh*
- *dyad (Itten): two complementary colours that balance into grey - every colour of the picture moves to the nearer one*
- nastavitve: `COLOR_HARMONY = complement`

## razcepljena komplementarna

- **SL:** razcepljena komplementarna · razcepljeni komplement
- **EN:** split complementary
- **DE:** geteilte Komplementärfarben
- **FR:** complémentaires adjacentes · complémentaire divisée
- *enakokraka triada (Itten): ena barva in sosedi njenega komplementa*
- *isosceles triad (Itten): one colour and the two neighbours of its complement*
- nastavitve: `COLOR_HARMONY = split`

## triada

- **SL:** triada · triadični akord · triadna harmonija
- **EN:** triad · triadic harmony
- **DE:** Dreiklang · Triade
- **FR:** triade · harmonie triadique
- *triadični akord (Itten): tri barve v enakostraničnem trikotniku (npr. primarne)*
- *triad (Itten): three colours in an equilateral triangle (e.g. the primaries)*
- nastavitve: `COLOR_HARMONY = triad`

## tetrada

- **SL:** tetrada · tetradični akord
- **EN:** tetrad · tetradic harmony · square harmony
- **DE:** Vierklang · Tetrade
- **FR:** tétrade · harmonie tétradique
- *tetradični akord (Itten): dva komplementarna para v kvadratu*
- *tetrad (Itten): two complementary pairs in a square*
- nastavitve: `COLOR_HARMONY = tetrad`

## analogna harmonija

- **SL:** analogna harmonija · sosednje barve
- **EN:** analogous harmony · analogous colours
- **DE:** analoge Harmonie · Nachbarfarben
- **FR:** harmonie analogue · couleurs voisines
- *analogna harmonija (Graves: harmonija = podobni elementi): sosednje barve v krogu, mirno in povezano*
- *analogous harmony (Graves: harmony = similar elements): neighbouring hues, calm and joined*
- nastavitve: `COLOR_HARMONY = analog`

## barve kot v predlogi

- **SL:** barve kot v predlogi · brez akorda
- **EN:** colours as in the picture · no chord
- **DE:** Farben wie im Bild
- **FR:** couleurs comme dans l'image
- *barve predloge, brez akorda (kot doslej)*
- *the picture's own colours, no chord (as before)*
- nastavitve: `COLOR_HARMONY = None`

## v rdeči

- **SL:** v rdeči
- **EN:** in red
- **DE:** in Rot
- **FR:** en rouge
- *akord se začne v rdeči*
- *the chord starts in red*
- nastavitve: `COLOR_HARMONY_HUE = 30.0`

## v oranžni

- **SL:** v oranžni
- **EN:** in orange
- **DE:** in Orange
- **FR:** en orange
- *akord se začne v oranžni*
- *the chord starts in orange*
- nastavitve: `COLOR_HARMONY_HUE = 60.0`

## v rumeni

- **SL:** v rumeni
- **EN:** in yellow
- **DE:** in Gelb
- **FR:** en jaune
- *akord se začne v rumeni*
- *the chord starts in yellow*
- nastavitve: `COLOR_HARMONY_HUE = 90.0`

## v zeleni

- **SL:** v zeleni
- **EN:** in green
- **DE:** in Grün
- **FR:** en vert
- *akord se začne v zeleni*
- *the chord starts in green*
- nastavitve: `COLOR_HARMONY_HUE = 150.0`

## v modri

- **SL:** v modri
- **EN:** in blue
- **DE:** in Blau
- **FR:** en bleu
- *akord se začne v modri (kobalt)*
- *the chord starts in (cobalt) blue*
- nastavitve: `COLOR_HARMONY_HUE = 265.0`

## v vijolični

- **SL:** v vijolični
- **EN:** in violet
- **DE:** in Violett
- **FR:** en violet
- *akord se začne v vijolični*
- *the chord starts in violet*
- nastavitve: `COLOR_HARMONY_HUE = 310.0`

## zadaj po obliki  *(še ni v stroju)*

- **SL:** zadaj po obliki
- **EN:** far by its form
- **DE:** hinten nach der Form
- **FR:** le fond selon sa forme
- *daljni plani po lastni obliki (nebo po oblakih, hribi navzdol po pobočju)*
- *far planes by their own form (sky by its clouds, hills down the slope)*
- nastavitve: `FLOW_FAR_MODE = form`

## zadaj vodoravno  *(še ni v stroju)*

- **SL:** zadaj vodoravno
- **EN:** far horizontal
- **DE:** hinten waagrecht
- **FR:** le fond horizontal
- *daljni plani vodoravno*
- *far planes horizontal*
- nastavitve: `FLOW_FAR_MODE = horizontal`

## tutti frutti

- **SL:** tutti frutti · naključne barve
- **EN:** tutti frutti · random colours
- **DE:** Tutti Frutti · zufällige Farben
- **FR:** tutti frutti · couleurs au hasard
- *risba: vsaka poteza dobi naključno barvo palete; stroj slika barvo za barvo, vmes umije čopič*
- *a drawing: every stroke gets a random paint of the palette; painted colour by colour, the brush washed in between*
- nastavitve: `RISBA_BARVANJE = tutti`

## barvna perspektiva

- **SL:** barvna perspektiva · barvni prostor
- **EN:** colour perspective · colour space
- **DE:** Farbperspektive · Farbraum
- **FR:** perspective chromatique · espace coloré
- *risba: prodorne barve (tople, temne) spredaj, umikajoče (hladne, svetle) zadaj - Itten, Leonardova modrikasta daljava*
- *a drawing: advancing paints (warm, dark) near, receding ones (cold, light) far - Itten, Leonardo's bluish distance*
- nastavitve: `RISBA_BARVANJE = prostor`

## komplementarna risba

- **SL:** komplementarna risba
- **EN:** complementary drawing
- **DE:** komplementäre Zeichnung
- **FR:** dessin complémentaire
- *risba: obrisi (najmočnejše poteze) v eni barvi, šrafura in detajl v komplementarni*
- *a drawing: the contours (the strongest strokes) in one paint, hatching and detail in its complement*
- nastavitve: `RISBA_BARVANJE = komplement`

## risba s pokrivnimi

- **SL:** risba s pokrivnimi · s pokrivnimi · pokrivne barve
- **EN:** drawing in opaque paints · opaque paints
- **DE:** deckende Farben
- **FR:** couleurs couvrantes
- *risba iz pokrivnih barv (sprednja vrsta posodic)*
- *a drawing from the opaque paints (front row of cups)*
- nastavitve: `RISBA_VRSTA = opaque`

## risba z lazurami

- **SL:** risba z lazurami · z lazurami · prozorne barve
- **EN:** drawing in glazes · transparent paints
- **DE:** lasierende Farben
- **FR:** couleurs transparentes
- *risba iz prozornih barv, lazur (zadnja vrsta posodic)*
- *a drawing from the glazes (back row of cups)*
- nastavitve: `RISBA_VRSTA = transparent`
