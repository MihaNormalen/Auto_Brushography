"""kamera.py - the camera LIVE in a window (2026-12-06), for watching and focusing while the machine works.

    python kamera.py

- the live picture, the SHARPNESS in the middle (bigger = sharper: turn the focus ring slowly),
- with the small machine (ko/STROJ = mini or BRUSOGRAF_STROJ=mini): its working area 150 x 150 drawn on top (from the rough
  calibration ko/mini_rough.json: X down, Y right in the picture),
- 5 times a second the picture is saved as ko/kamera_zadnja.jpg - other programs (paint.py through vision.open_camera,
  and Claude) read it while this window has the camera. Q / Esc closes. Nothing on the machine moves."""
import json
import os
import time

import cv2
import numpy as np

import settings as S
import vision as V

HERE = os.path.dirname(os.path.abspath(__file__))
LAST = os.path.join(HERE, "ko", "kamera_zadnja.jpg")


def area_lines():
    """the small machine's working area (mm -> px) from ko/mini_rough.json, or None."""
    f = os.path.join(HERE, "ko", "mini_rough.json")
    if getattr(S, "STROJ", None) != "mini" or not os.path.isfile(f):
        return None
    d = json.load(open(f))
    ok = [(p, q) for p, q in zip(d["pts"], d["px"]) if q]
    H, _ = cv2.findHomography(np.float32([p for p, _ in ok]), np.float32([q[:2] for _, q in ok]))
    mx, my = float(getattr(S, "MACHINE_X_MAX", 150)), float(getattr(S, "MACHINE_Y_MAX", 150))
    out = []
    for g in range(0, int(mx) + 1, 30):
        out.append((cv2.perspectiveTransform(np.float32([[[g, 0], [g, my]]]), H)[0], g == 0 or g >= mx))
    for g in range(0, int(my) + 1, 30):
        out.append((cv2.perspectiveTransform(np.float32([[[0, g], [mx, g]]]), H)[0], g == 0 or g >= my))
    o = cv2.perspectiveTransform(np.float32([[[0, 0]]]), H)[0][0]
    return out, o


def main():
    cap = V.open_camera(shared=False)
    grid = area_lines()
    best, last_save = 0.0, 0.0
    cv2.namedWindow("kamera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("kamera", 1280, 720)
    while True:
        ok, f = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        now = time.time()
        if now - last_save > 0.2:
            cv2.imwrite(LAST + ".tmp.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            try:
                os.replace(LAST + ".tmp.jpg", LAST)
            except OSError:                    # a reader has the file open this instant (Windows): next time
                pass
            last_save = now
        h, w = f.shape[:2]
        mid = cv2.cvtColor(f[h // 3: 2 * h // 3, w // 3: 2 * w // 3], cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(mid, cv2.CV_64F).var()
        best = max(best, sharp)
        v = f.copy()
        if grid:
            for (a, b), edge in grid[0]:
                cv2.line(v, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 220, 255) if edge else (0, 140, 200), 4 if edge else 2)
            o = grid[1]
            cv2.putText(v, "0,0", (int(o[0]) + 8, int(o[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
        cv2.rectangle(v, (w // 3, h // 3), (2 * w // 3, 2 * h // 3), (255, 255, 255), 1)
        cv2.putText(v, f"ostrina {sharp:6.0f}   najboljsa {best:6.0f}   (Q = konec)", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
        cv2.putText(v, f"ostrina {sharp:6.0f}   najboljsa {best:6.0f}   (Q = konec)", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
        cv2.imshow("kamera", v)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), ord("Q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
