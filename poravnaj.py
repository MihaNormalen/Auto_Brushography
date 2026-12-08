"""poravnaj.py - live camera with the OLD view (when the calibration was made) laid over it: move the board / the camera until
the two pictures sit on top of each other. Shows how far off it is (pixels and about mm). q or Esc = close.
    python poravnaj.py [old_picture]"""
import sys
import cv2
import numpy as np
import vision as V

old = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "ko/situacija2.jpg")
cap = V.open_camera(shared=False)
g_old = np.float32(cv2.cvtColor(old, cv2.COLOR_BGR2GRAY))
while True:
    ok, f = cap.read()
    if not ok:
        continue
    (dx, dy), resp = cv2.phaseCorrelate(g_old, np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    mix = cv2.addWeighted(f, 0.5, old, 0.5, 0)
    ok_ = abs(dx) < 3 and abs(dy) < 3
    txt = f"off by {dx:+.0f} px, {dy:+.0f} px  (about {dx / 4.2:+.1f} / {dy / 4.2:+.1f} mm)" + ("   OK" if ok_ else "")
    cv2.putText(mix, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 0) if ok_ else (0, 0, 255), 3)
    cv2.imshow("poravnaj (q = close)", cv2.resize(mix, (1280, 720)))
    if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
        break
cap.release()
cv2.destroyAllWindows()
