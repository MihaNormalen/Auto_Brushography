"""
palette_v2.py - writes palette_holder_v2.stl: the palette with the cups TURNED 90 degrees (2026-12-03, user).

    python hardware/palette_v2.py

The same cups as palette.py (outside about 43.1 x 25.9 mm) stand across the holder, so more fit along it: each holder piece
holds 2 rows x COLS pockets and fits a printer bed of MAX_L. Print the piece TWICE; turn the second one by 180 degrees so
the two THIN end walls (JOINT_WALL each) meet: together they are one DIVIDER wide, so all pockets of the whole palette lie
at one even spacing (simple for the machine's cup places). Row 1 = opaque (nearer the paper), row 2 = transparent, as now.
Finger notches in the long walls lift a cup out. Height field of boxes, no supports (mesh code of rinse_container.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rinse_container import check_closed, heightfield_mesh, write_stl      # noqa: E402
import palette as P1                                                        # noqa: E402

COLS = 5                    # pockets per row in one piece (two pieces: 2 x 10 = 20 pockets for 18 colours + 2 spare)
ROWS = 2
MAX_L = 180.0               # the printer's longest print
HOLDER_FLOOR, POCKET_H = P1.HOLDER_FLOOR, P1.POCKET_H
OUTER_WALL, DIVIDER = P1.OUTER_WALL, P1.DIVIDER
JOINT_WALL = DIVIDER / 2    # the end wall where two pieces meet: two of them make one divider
NOTCH_W, NOTCH_LEFT = 12.0, P1.NOTCH_LEFT

PX_OLD, PY_OLD = P1.pocket_size()        # the old pocket (43.7 along x 26.5 across); turned: 26.5 along x 43.7 across
POCKET_ALONG, POCKET_ACROSS = PY_OLD, PX_OLD


def size():
    L = OUTER_WALL + COLS * POCKET_ALONG + (COLS - 1) * DIVIDER + JOINT_WALL
    W = 2 * OUTER_WALL + ROWS * POCKET_ACROSS + (ROWS - 1) * DIVIDER
    return L, W


def holder_boxes():
    L, W = size()
    top = HOLDER_FLOOR + POCKET_H
    b = [(0, L, 0, W, HOLDER_FLOOR)]                                                  # floor
    b += [(0, OUTER_WALL, 0, W, top), (L - JOINT_WALL, L, 0, W, top)]                 # full end wall | thin joint wall
    for c in range(1, COLS):                                                          # the dividers across
        x = OUTER_WALL + c * POCKET_ALONG + (c - 1) * DIVIDER
        b.append((x, x + DIVIDER, 0, W, top))
    y = OUTER_WALL + POCKET_ACROSS                                                    # the divider between the two rows
    b.append((0, L, y, y + DIVIDER, top))
    for y0, y1 in ((0, OUTER_WALL), (W - OUTER_WALL, W)):                             # long walls with a notch per cup
        xs = [0.0]
        for c in range(COLS):
            cx = OUTER_WALL + c * (POCKET_ALONG + DIVIDER) + POCKET_ALONG / 2
            xs += [cx - NOTCH_W / 2, cx + NOTCH_W / 2]
        xs.append(L)
        for k in range(0, len(xs), 2):
            b.append((xs[k], xs[k + 1], y0, y1, top))
        for k in range(1, len(xs) - 1, 2):
            b.append((xs[k], xs[k + 1], y0, y1, HOLDER_FLOOR + NOTCH_LEFT))
    return b


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    L, W = size()
    if L > MAX_L:
        sys.exit(f"one piece would be {L:.1f} mm long, more than MAX_L {MAX_L:g} - fewer COLS")
    tris = heightfield_mesh(holder_boxes())
    bad = check_closed(tris)
    write_stl(tris, os.path.join(here, "palette_holder_v2.stl"))
    pitch = POCKET_ALONG + DIVIDER
    print(f"palette_holder_v2.stl: {len(tris)} triangles, " + ("closed and watertight" if bad == 0 else f"{bad} OPEN EDGES (do not print)"))
    print(f"   one piece {L:.1f} x {W:.1f} x {HOLDER_FLOOR + POCKET_H:g} mm, {ROWS} x {COLS} pockets {POCKET_ALONG:.1f} x {POCKET_ACROSS:.1f} mm "
          f"(the old cups, turned); print 2 -> palette {2 * L:.1f} x {W:.1f} mm, {2 * ROWS * COLS} pockets, "
          f"all at {pitch:.1f} mm spacing (the thin joint walls {JOINT_WALL:g} + {JOINT_WALL:g} mm = one divider)")


if __name__ == "__main__":
    main()
