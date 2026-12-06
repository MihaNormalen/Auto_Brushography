# machines/mini.py - the openBrushograph / mini_brushograph (ESP32 + FluidNC), 2026-12-06 template.
# Use it: write "mini" into ko/STROJ (or set BRUSOGRAF_STROJ=mini). Everything not set here comes from settings.py.
# The numbers marked ??? are measured on the machine (Zagreb, 2026-12-07).
FIRMWARE = "fluidnc"         # GRBL dialect: $H homing, G4 P0 instead of M400, no M204/M114 (machine.py translates)
SERIAL_PORT = "COM?"         # ??? the ESP32's port (Device Manager -> Ports); FluidNC also offers WiFi telnet :23
SERIAL_BAUD = 115200
MACHINE_X_MIN = 0.0
MACHINE_Y_MIN = 0.0
MACHINE_X_MAX = 200.0        # ??? travel in X (mm)
MACHINE_Y_MAX = 200.0        # ??? travel in Y (mm)
# also to measure there: the camera above it (calibrate: lens, dots, probe), the paint dishes / cups and the rinse
# container (or none: CUP_FILE = None, RINSE_FILE = None), the brush's touch height (probe), feeds and accelerations
# NO END STOPS (user, 2026-12-06): no $H. At the start the head is put by hand on a marked spot (front left corner) and the
# program sets zero there (G92 X0 Y0; FluidNC may also need $X to clear the alarm). The camera calibration (dots, probe)
# then finds where the strokes really land, as on the big brushograph. Never move beyond MACHINE_*_MAX: nothing stops it.
HOME = "manual"
