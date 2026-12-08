"""mini_test.py - the first moves of the small machine (openBrushograph "doms", FluidNC), step by step (2026-12-06).
Every move waits for Enter first; Ctrl+C stops (the brush goes up). Uses machines/mini.py (sets ko/STROJ = mini itself).

    python mini_test.py smeri       1) the axes: where do +X, +Y, +Z go?  (small moves, brush UP)
    python mini_test.py mere        2) 50 mm in X and Y - measure them with a ruler (steps_per_mm right?)
    python mini_test.py zracnost    3) backlash: a comb of short strokes, painted from both sides - the offset between
                                       the two rows is the play; write it into machines/mini.py (BACKLASH_X_MM / _Y_MM)
    python mini_test.py dotik       4) the touch height: the brush goes down in 0.2 mm steps, you say when it touches

BEFORE: the head on the marked spot (front left), brush UP, then switch doms on (its zero is where the head stands)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["BRUSOGRAF_STROJ"] = "mini"
sys.path.insert(0, HERE)
import machine as M
import settings as S

UP = 3.0          # mm above zero: the brush in the air (zero Z = where Z stood at power-on, brush UP)


def go(m, line, ask=True):
    if ask:
        input(f"   Enter = {line}   (Ctrl+C = stop) ")
    m.send_line(line)
    m.send_line("M400")


def smeri(m):
    print("The brush stays UP. Watch which way the head goes.")
    go(m, f"G0 Z{UP} F300")
    go(m, "G0 X20 F600"); print("   -> was that +X to the RIGHT?")
    go(m, "G0 X0 F600")
    go(m, "G0 Y20 F600"); print("   -> was that +Y AWAY from you (to the back)?")
    go(m, "G0 Y0 F600")
    go(m, f"G0 Z{UP + 5} F300"); print("   -> did the brush go UP with +Z?")
    go(m, f"G0 Z{UP} F300")


def mere(m):
    print("Mark the brush tip's place now (a pencil dot under it), then measure the moves with a ruler.")
    go(m, f"G0 Z{UP} F300")
    go(m, "G0 X50 F800"); print("   -> 50 mm in X? (else: steps_per_mm in FluidNC's config x 50 / measured)")
    go(m, "G0 X0 F800")
    go(m, "G0 Y50 F800"); print("   -> 50 mm in Y?")
    go(m, "G0 Y0 F800")


def zracnost(m, z_paint):
    """short vertical strokes at X 20, 25, ... approached from the LEFT, then the same X approached from the RIGHT,
    a row lower; the same for Y. The offset between the two rows = the play (the compensation is OFF for this test)."""
    m._bl = None                                       # measure WITHOUT compensation
    print(f"Strokes at Z {z_paint} (brush with paint). The compensation is off for this test.")
    for row, (start, xs) in enumerate(((0, [20, 30, 40]), (60, [40, 30, 20]))):
        y0 = 40 - row * 12
        go(m, f"G0 Z{UP} F300")
        go(m, f"G0 X{start} Y{y0} F800")
        for x in xs:
            m.send_line(f"G0 X{x} Y{y0} F800"); m.send_line(f"G1 Z{z_paint} F300")
            m.send_line(f"G1 Y{y0 + 8} F400"); m.send_line(f"G0 Z{UP} F300"); m.send_line(f"G0 Y{y0} F800")
    print("   -> X: the lower strokes (from the right) are shifted by the play in X: measure it")
    for col, (start, ys) in enumerate(((0, [20, 30, 40]), (60, [40, 30, 20]))):
        x0 = 80 + col * 12
        go(m, f"G0 Z{UP} F300")
        go(m, f"G0 X{x0} Y{start} F800")
        for y in ys:
            m.send_line(f"G0 X{x0} Y{y} F800"); m.send_line(f"G1 Z{z_paint} F300")
            m.send_line(f"G1 X{x0 + 8} F400"); m.send_line(f"G0 Z{UP} F300"); m.send_line(f"G0 X{x0} F800")
    print("   -> Y: the right column (from above) is shifted by the play in Y: measure it")
    go(m, f"G0 Z{UP} F300", ask=False)


def dotik(m):
    """(12-08) over the MIDDLE of the sheet (ko/cp_paper.json, else X99 Y102); 't' = it touches: Z0 is set THERE (G10 L20),
    the mini paints from zero at the touch (ZERO_AT_TOUCH)."""
    import json
    try:
        x, y = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ko", "cp_paper.json")))["frame"]["origin_mm"]
    except Exception:
        x, y = 99.0, 102.0
    print(f"The brush goes over the middle of the sheet (X{x:.0f} Y{y:.0f}), then down in 0.2 mm steps. Say when it just touches.")
    go(m, "G90", ask=False)
    go(m, "G0 Z12 F300", ask=False)
    go(m, f"G0 X{x:.1f} Y{y:.1f}", ask=False)
    go(m, f"G0 Z{UP} F300", ask=False)
    z = UP
    while z > -10:
        a = input(f"   Z {z:.1f}: Enter = 0.2 mm lower, t = it touches now, q = stop ").strip().lower()
        if a == "t":
            m.send_line("G10 L20 P0 Z0"); m.send_line("M400")
            print(f"\n   TOUCH at Z {z:.2f} of the old zero: Z0 is now HERE, on the paper.")
            break
        if a == "q":
            break
        z -= 0.2
        m.send_line(f"G1 Z{z:.2f} F200"); m.send_line("M400")
    go(m, f"G0 Z{UP} F300", ask=False)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("smeri", "mere", "zracnost", "dotik"):
        sys.exit(__doc__)
    M.VERBOSE = True
    m = M.LerdgeSerial()
    m.connect()
    try:
        print("status:", m.query("?", timeout=3))
        if what == "smeri":
            smeri(m)
        elif what == "mere":
            mere(m)
        elif what == "zracnost":
            zracnost(m, float(input("   the touch height Z (from 'dotik', e.g. -2.4): ")) - 0.3)
        else:
            dotik(m)
    except KeyboardInterrupt:
        print("\nstopped: brush up")
        m.send_line(f"G0 Z{UP} F300")
    finally:
        m.disconnect()


if __name__ == "__main__":
    main()
