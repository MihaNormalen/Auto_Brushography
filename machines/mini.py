# machines/mini.py - the openBrushograph / mini_brushograph "doms" (ESP32 + FluidNC v4.1.1, ULN2003 + 28BYJ-48, half step).
# Use it: write "mini" into ko/STROJ (or set BRUSOGRAF_STROJ=mini). Everything not set here comes from settings.py.
# Read from the machine itself 2026-12-06 ($I, $CD over the network); ??? = still to measure on the machine.
FIRMWARE = "fluidnc"           # GRBL dialect: machine.py translates M400 -> G4 P0.01, M115 -> $I, G28 -> G0 to zero, drops M204/M206
def _doms_port(name="doms.local", memo=BASE_DIR / "ko" / "doms_ip.txt"):
    """over Wi-Fi (FluidNC telnet). The phone hotspot has no .local names (2026-12-07): the last address found is kept in
    ko/doms_ip.txt and used when the name does not resolve. By USB it would be "COM?"."""
    import socket
    try:
        ip = socket.gethostbyname(name)
        memo.write_text(ip)
    except OSError:
        ip = memo.read_text().strip() if memo.is_file() else name
    return f"socket://{ip}:23"


SERIAL_PORT = _doms_port()
SERIAL_BAUD = 115200
Z_CONTROLLER_SHIFT_MM = 0.0    # (the big machine shifts Z for its controller; FluidNC takes Z as it is)

# travel ($CD: max_travel_mm 200 / 200 / 100, soft limits off - NOTHING stops it beyond this)
MACHINE_X_MIN = 0.0
MACHINE_Y_MIN = 0.0
MACHINE_X_MAX = 200.0
MACHINE_Y_MAX = 200.0

# speeds: FluidNC caps X/Y at 1000 mm/min, Z at 600, acceleration 40 / 30 mm/s2 (small steppers - slower than the big one)
FEED_TRAVEL = 1000
PAINT_FEED = 800
PLUNGE_FEED = 600

# NO END STOPS, NO PROBE: FluidNC's startup line (G10 P0 L20 X0 Y0 Z0) makes zero wherever the head stands at power-on.
# So: before switching it on, put the head on the marked spot (front left corner, brush UP). 'Home' (G28) = back to that zero.
# The camera calibration (dots) then finds where the strokes really land. Never send moves beyond MACHINE_*_MAX.
HOME = "manual"
# ??? still to measure there: the brush's touch height (no probe pin: by hand / a test line), the camera above it
# (lens, dots), the paint dishes (or one colour first: CUP_FILE = None), the rinse container (RINSE_FILE = None until then)

# BACKLASH (play in the small geared steppers): machine.py takes it up while sending (Dominik's Backlash_fix, for a stream).
# 0.5 / 1.6 are the defaults of Backlash_fix - measure them on doms (a test pattern of lines both ways) and correct here.
BACKLASH_X_MM = 0.5
BACKLASH_Y_MM = 0.5
BACKLASH_FEED = 200

# HOMING BY THE FRAME (user, 2026-12-06): 150 mm to -X -Y (the steppers slip at the ends), -10 mm in Z, zero there.
# Working area 150 x 150 mm, Z up to 20.
HOME = "stall"
HOME_STALL_XY_MM = 150
HOME_STALL_Z_MM = None      # (12-06 later) the brush is in: Z is NOT driven into a stop; Z 0 = the brush touching the paper, set by hand
MACHINE_X_MAX = 150.0
MACHINE_Y_MAX = 150.0
Z_MAX_WORK_MM = 20.0

# CAMERA: the brushograph's camera sees the mini on its table (2026-12-06), but higher than the big machine's paper and
# with another zero - its own calibration, never the big machine's calibration.npz
CALIBRATION_FILE = str(BASE_DIR / "calibration_mini.npz")

# Z (user, 2026-12-06): Z 0 = the brush touching the paper; safe travel height 12 mm
HOME_LIFT_Z = 12.0
Z_SAFE_DIP = 12.0
TRAVEL_MM = 3.0

# WHERE THE HEAD WAITS while the camera photographs (user: never on 0,0 over the paper). X 0, Y 150: the rail stands right
# of the paper, the head at the top - paper and palette free. (The big machine's SNAPSHOT_Y 453 would be far beyond travel.)
SNAPSHOT_X = 0.0
SNAPSHOT_Y = 150.0
PARK_X = 0.0
PARK_Y = 150.0
# the big machine's cups and rinse container are NOT this machine's: off until the mini's own are measured
CUP_FILE = None
RINSE_FILE = None
DIP_X = 0.0                  # ??? the mini's paint cups (palette left of the rail): to measure
DIP_Y = 0.0

# THE MINI'S OWN DATA FILES (never the big machine's): its probe result, its paper
PROBE_FILE = "probe_result_mini.json"
PAPER_FILE = str(BASE_DIR / "paper_mini.json")
# the black cup (bottom of the palette left of the rail): where the machine stands so that the TIP is over it
# (found by the camera 2026-12-06, the head photographed over it - about 5 mm off at most; the probe corrects the rest)
DIP_X = 141.4
DIP_Y = 10.0

# a small sheet: a smaller signature
SIGN_WIDTH_MM = 20.0
SIGN_YEAR_MM = 4.0

# PROBE on the small sheet (2026-12-06): the rail stands over one edge while the camera looks -> two lines, on the free edges
PROBE_COUNT = 2
PROBE_PAIR = ("top", "bottom")

# HOW DEEP THE BRUSH MAY PRESS (user, 2026-12-08): at most 3 mm below the paper - a different machine than the big one
# (the big one goes 6). Z 0 is set by hand with the brush just touching, so the floor is 3 mm under it with the probe's
# contact (~0.6 mm, 12-07) counted in: nothing - strokes, probe ramps, repairs, dips - is ever sent below Z_MIN_MM.
Z_MIN_MM = -2.4
PROBE_BELOW_MM = 3.0

# THE CUPS (user, 2026-12-08: "picking containers is not ok, limit yourself to where they are"). The camera found a "dish"
# at X 63 Y -93 (out of reach) because a dish may be 200 mm from DIP on the big machine. The mini's palette is one row of
# small square cups along the X axis at Y about 0..5 (12-08 calibration: white X 4, blue 43, magenta 77, yellow 110,
# black 142): a dish only counts within 12 mm of DIP_X / DIP_Y, else the brush dips at DIP_X / DIP_Y itself.
DIP_X = 142.0
DIP_Y = 4.0
PALETTE_RADIUS_MM = 12.0
# the dip moves for a cup ~15 mm wide (the big machine's are for round dishes 50 mm across)
PAINT_DIP_JITTER = 2.0
PAINT_DIP_SPIRAL_R = 3.0
PAINT_WIPE_R = 6.0

# HIGHER OVER THE CUPS (user, 2026-12-08: "dragging over the other containers going in and out of the dip"): the travel to
# and from a cup and the wipe's way out go this high over the paper's touch (Z_MAX_WORK_MM 20 is the top of the axis).
HIGH_MM = 18.0
WIPE_EXIT_MM = 14.0

# (user, 2026-12-08) at most Z -2.5; the safe height over the cups 12 mm; the cups are SQUARE (about 22 mm inside) - the
# preview draws them as squares, not as the big machine's round dishes
Z_MIN_MM = -2.5
HIGH_MM = 12.0
WIPE_EXIT_MM = 12.0
DISH_SQUARE_MM = 22.0

# 12-08: Z 0 is set by hand with the tip on the paper on every sheet, so the probe expects the touch at 0
# (the remembered contact from an earlier Z 0 sent the ramps 3 mm too high: no marks).
ZERO_AT_TOUCH = True

# 12-08: the small brush holds little paint: dip far more often than the big machine (70-90 mm for a 4.5 mm stroke).
# 20-30 mm for a 1.5 mm line; a 2.6 mm mark counts 1.7x (dips after ~12-18 mm), a 1.1 mm line 0.7x (~27-40 mm).
DIP_MIN_MM = 20.0
DIP_MAX_MM = 30.0
DIP_REF_WIDTH_MM = 1.5

# 12-08: the rough camera calibration can be 2-3 mm off at the sheet's edge (a probe mark landed on the edge): lines further in
PROBE_INSET_MM = 3.0

# 12-08 THE NEW PALETTE (paleta/paleta_mini.py: 120 x 50 x 9 mm, 12 cups 18.5 x 16.2, rinser + blotter towards the paper),
# measured with the camera: ko/paleta_mini_polozaj.json. Front row (cups 1-6) at Y 16.3, back row (7-12) at Y -1.1: the
# machine stops at Y 0, so a back cup is dipped at Y 2.5 (its paper-side half). Rinser centre (108.1, 31.6), blotter (49.1, 31.6).
# The paper must start at Y >= 44 (the palette's front edge is at Y 39).
PALETTE_MINI = "ko/paleta_mini_polozaj.json"
DIP_X = 144.2                # cup 1 until the colours are placed
DIP_Y = 16.3
PALETTE_RADIUS_MM = 8.0      # half a cup: a dish found further away is not used
DISH_SQUARE_MM = 17.0
PAINT_DIP_SPIRAL_R = 2.5
PAINT_WIPE_R = 5.5           # the wipe stays inside the 16 mm cup
HIGH_MM = 12.0               # 3 mm over the 9 mm rims

# 12-08 COLOUR ON THE MINI: the same cups / rinse logic as the big machine, at the mini palette's size (9 mm rims, 0.6 mm floor).
CUP_FILE = "cups_mini.json"
RINSE_FILE = "rinse_mini.json"
CUP_REFIT = False                       # the palette sits in its holders: no camera re-fit of the big machine's pieces
CUP_HOLDER_MM = (120.0, 50.0)
CUP_INSIDE_MM = (18.5, 16.2)            # along X, across (Y)
CUP_RIM_MM = 9.0                        # the rims over the board
CUP_FLOOR_MM = 0.6
CUP_CLEAR_MM = 3.0
CUP_ROW_SAME_COLOUR = False             # the mini's back row holds OTHER colours than the front row
CUP_WHITE_CUPS = (1, 7)                 # the white cups (opaque and transparent white, the left end in X)
CUP_OPAQUE_SIDE = "paper"
CUP_KEEP_OUT_MM, CUP_LOCK_MM = 3.0, 2.0
CUP_WIPE_BELOW_RIM_MM, CUP_WIPE_PAST_RIM_MM, CUP_WIPE_SPREAD_MM = 2.0, 2.0, 4.0
CUP_STIR_MM, CUP_MIX_WALL_MM, CUP_MIX_ZIGZAG_MM, CUP_MIX_ZIGZAG_WALL_MM, CUP_MIX_BOB_MM = 2.5, 3.0, 2.0, 4.0, 1.0
RINSE_BOX_MM = (91.0, 12.0, 9.0)        # the rinser: length, width, rim height
RINSE_PAPER_MM = 0.15
RINSE_CLEAR_MM = 3.0
RINSE_SCRUB_BELOW_RIM_MM = 6.5          # scrub at 2.5 mm over the board: through the 5 mm obstacles, in the water
RINSE_END_MARGIN_MM, RINSE_KEEP_OUT_MM, RINSE_LOCK_MM, RINSE_WALL_MM = 6.0, 3.0, 2.0, 1.2
RINSE_DRY_INSIDE_MM, RINSE_BOB_MM, RINSE_PRESS_MM = 10.0, 2.0, 1.5
BLOT_BELOW_RIM_MM, BLOT_PRESS_MM, BLOT_STEP_MM = 1.5, 1.0, 2.0   # the paper towel fills the 8 mm bed up to the rim
RINSE_SEEN_BIGGER = 1.05                # the camera sees the 9 mm palette 5 % bigger (measured 126 x 53 for 120 x 50)
# the paper side of a front cup IS the rinser: the wipe slides over the rim AT rim height and lifts right after, never into it
CUP_WIPE_BELOW_RIM_MM, CUP_WIPE_PAST_RIM_MM = 0.0, 0.5
CUP_HOLDER_MM = (120.0, 36.0)           # the no-go area of the cups = the two cup rows (the rinser has its own)
CUP_DETECT = False                      # the big machine's palette search found "holders" off the board: the mini's places are fixed
CUP_DIAGONAL_CLIMB = False             # the rinser lies between the cups and the paper: up to the safe height first, then across
# 12-08 (user: "margins as small as possible, probes as close to the edge as possible"): probe lines 3 mm in, the picture 5 mm
PAINT_MARGIN_MM = 5.0

# 12-08 COLOUR PAINTING on the mini (color_paint.py). The front row holds the big machine's opaque set (yellow, blue, magenta,
# green, black, white: their colour is read in the cup). The back row holds OTHER glazes: yellow (transparent, looks brown in the cup; user 12-08), indigo (cyan row),
# crimson (magenta row), black (green + black rows). One coat lets through (linear R, G, B) - guesses, measured from the first pass on.
COLOR_PAINTS = {
    "blue":   {"t": (0.35, 0.50, 0.75), "show": "indigo"},
    "red":    {"t": (0.85, 0.30, 0.40), "show": "crimson"},
}
COLOR_MEASURED_FILE = "cp_measured_mini.json"   # the mini's own measurements (the big machine's paints are others)
COLOR_MARGIN_MM = 5.0
COLOR_TEST_STRIP_MM = 0.0                       # no strip of test strokes: the picture as big as the paper allows

# 12-08 after the first colour pass (user: "it should dip to the bottom, it did not even touch the colour; removing the excess is
# not working; no long mixing before using a colour"):
CUP_DIP_START_MM, CUP_DIP_END_MM = 0.4, 0.1    # the brush goes to the cup's bottom (0.4 -> 0.1 mm over the floor as the cup empties)
CUP_DEEPER_STEP_MM = 0.2
CUP_WIPE_BELOW_RIM_MM = 1.5                    # the excess off: the tip 1.5 mm under the rim, pulled onto the wall facing the paper ...
CUP_WIPE_PAST_RIM_MM = -0.6                    # ... ending ON the 1.2 mm wall (not past it: there is the rinser), then up
CUP_MIX_S = 0.0                                # no stirring before use
CUP_STIR_MM = 2.0                              # the back cups' reachable half is narrow: stir + jitter stay between Y 0 and the wall
CUP_STIR_LOOPS, CUP_STIR_MM = 0, 0.0           # (user: "it still mixed") no circling in the cup: straight down, a pause, up and wipe
CUP_SOAK_MS = 400                              # the hairs take up paint while resting at the bottom
PALETTE_FOLLOW = True                  # every job finds the palette by its picture: cups, rinser and blotter follow it (paleta_mini_cups.py)
# (12-08 21:10) THE CAUSE of the "moved camera": the camera's own zoom/pan/tilt. settings.py forces 0/0/0 (the big machine's full
# picture), but the camera does not always take it - the picture jumped between two views (zoom 25 = the mini's calibrated view,
# zoom 0 = wider and darker). The mini's view, set every time the camera opens:
CAMERA_ZOOM = 25
CAMERA_PAN = -129
CAMERA_TILT = -21
