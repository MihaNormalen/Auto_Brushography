import time
"""
machine.py - the serial link to the Lerdge K, plus the few things every program does with the machine:
open it and home it, and lift + park the toolhead.
"""
import re, time, threading
import serial
from settings import SERIAL_PORT, SERIAL_BAUD, SERIAL_TIMEOUT, HOME_LIFT_Z, ACCEL_TRAVEL, FEED_TRAVEL
import settings as _SET
FIRMWARE = str(getattr(_SET, "FIRMWARE", "marlin")).lower()   # (2026-12-06) "marlin" (Lerdge K) or "fluidnc" (machines/<name>.py)
_NUM = re.compile(r"([XYZF])(-?\d+(?:\.\d+)?)", re.I)


class Backlash:
    """(2026-12-06) backlash compensation while the G-code is SENT (Dominik's Backlash_fix / FluidNC-Backlash-Fixer, here
    for a stream): when an axis turns round, a short G0 first takes up the play (BACKLASH_X_MM / BACKLASH_Y_MM), and from
    then on that axis is sent shifted by it. Only X and Y; Z, F and everything else stay exactly as they were (also Z0).
    Absolute moves only (G90); G92 / G10 L20 set a new logical position."""

    def __init__(self, bx, by, threshold=0.05, feed=200, xmax=1e9, ymax=1e9):
        self.b = {"X": float(bx), "Y": float(by)}
        self.threshold, self.feed, self.max = threshold, int(feed), {"X": xmax, "Y": ymax}
        self.reset(0.0, 0.0)
        self.f = None                                     # the last feed the G-code asked for (F is modal: the fix must not keep it)

    def reset(self, x, y):
        self.pos = {"X": x, "Y": y}; self.off = {"X": 0.0, "Y": 0.0}; self.dir = {"X": 0, "Y": 0}

    def _phys(self, a, v):
        return min(max(v + self.off[a], 0.0), self.max[a])

    def lines(self, line):
        head = line.split()[0].upper()
        vals = {m.group(1).upper(): float(m.group(2)) for m in _NUM.finditer(line)}
        if head == "G92" or (head == "G10" and "L20" in line.upper()):
            self.reset(vals.get("X", self.pos["X"]), vals.get("Y", self.pos["Y"]))
            return [line]
        if "F" in vals and head in ("G1", "G01", "G2", "G3"):
            self.f = vals["F"]
        if head in ("G2", "G3", "G02", "G03") and ("X" in vals or "Y" in vals):   # an arc: end shifted like its start
            new = _NUM.sub(lambda m: f"{m.group(1)}{self._phys(m.group(1).upper(), float(m.group(2))):.3f}"
                           if m.group(1).upper() in ("X", "Y") else m.group(0), line)
            for a in ("X", "Y"):
                if a in vals:
                    self.pos[a] = vals[a]
            return [new]
        if head not in ("G0", "G1", "G00", "G01") or not ("X" in vals or "Y" in vals):
            return [line]
        out = []
        for a in ("X", "Y"):
            if a not in vals or not self.b[a]:
                continue
            d = vals[a] - self.pos[a]
            if abs(d) <= self.threshold:
                continue
            nd = 1 if d > 0 else -1
            if self.dir[a] and nd != self.dir[a]:              # it turns round: take up the play first
                self.off[a] += self.b[a] if nd > 0 else -self.b[a]
                out.append(f"G0 X{self._phys('X', self.pos['X']):.3f} Y{self._phys('Y', self.pos['Y']):.3f} F{self.feed}")
            self.dir[a] = nd
        new = _NUM.sub(lambda m: f"{m.group(1)}{self._phys(m.group(1).upper(), float(m.group(2))):.3f}"
                       if m.group(1).upper() in ("X", "Y") else m.group(0), line)
        if out and "F" not in vals and self.f and head in ("G1", "G01"):   # after the fix's F: the stroke's own speed again
            new = new.split(";")[0].rstrip() + f" F{self.f:g}"
        for a in ("X", "Y"):
            if a in vals:
                self.pos[a] = vals[a]
        return out + [new]

_IGNORE = [re.compile(p) for p in (r'^echo:', r'^busy:', r'^T:\d', r'^Cap:', r'^\s*$')]
VERBOSE = True
LINE_HOOK = None      # optional callable(line) - lets a monitor watch G-code without printing it


class LerdgeSerial:
    def __init__(self, port=SERIAL_PORT, baud=SERIAL_BAUD, timeout=SERIAL_TIMEOUT):
        self.port, self.baud, self.timeout = port, baud, timeout
        self.ser = None
        self._lock = threading.Lock()
        self._log = []
        self.last_error = None

    def connect(self):
        print(f"Connecting to {self.port} @ {self.baud} baud...")
        if "://" in str(self.port):                       # (2026-12-06) over the network, e.g. socket://doms.local:23 (FluidNC)
            self.ser = serial.serial_for_url(self.port, timeout=1, write_timeout=5)
        else:
            self.ser = serial.Serial(self.port, self.baud, timeout=1, write_timeout=5)
        time.sleep(3.0)                                  # opening the port resets many boards: wait until it answers
        self.ser.reset_input_buffer()
        time.sleep(2)
        time.sleep(0.1); self.ser.reset_input_buffer()
        print("Connected.")
        print(f"Firmware: {self.query('M115', timeout=5)[:120]}")
        import settings as _S                             # (2026-11-21) the controller allows only Z 0..50 (M211): its switch is set to
        zs = float(getattr(_S, "Z_CONTROLLER_SHIFT_MM", 0.0) or 0.0)   # read Z zs (M206, applied at the next Z homing) and every
        self.query(f"M206 Z{zs:.3f}", timeout=5)          # Z we send gets + zs: for the program Z 0 = the switch, below = negative
        self.zshift = zs
        if zs:
            print(f"Z: 0 = the switch (the brush touches), down to Z_MIN_MM {float(getattr(_S, 'Z_MIN_MM', 0.0)):g}; "
                  f"the controller gets every Z + {zs:g} (Z_CONTROLLER_SHIFT_MM)")

    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close(); print("Disconnected.")

    def __enter__(self): self.connect(); return self
    def __exit__(self, *_): self.disconnect()

    zshift = 0.0

    def _fluidnc(self, line):
        """(2026-12-06) the Marlin words the program uses -> FluidNC (GRBL): the openBrushograph / mini (machines/mini.py).
        None = not sent (FluidNC has no such thing; its accelerations are in its own config)."""
        head = line.split()[0].upper()
        if head == "M400":
            return "G4 P0.01"                             # GRBL waits for all moves to finish before a dwell
        if head == "G4" and "P" in line.upper():         # Marlin: G4 P = MILLISECONDS; GRBL/FluidNC: G4 P = SECONDS (12-06: G4 P120 waited 2 min)
            import re as _re
            m_ = _re.search(r"P(-?\d+(?:\.\d+)?)", line, _re.I)
            if m_:
                return f"G4 P{float(m_.group(1)) / 1000.0:.3f}"
        if head == "M115":
            return "$I"
        if head in ("M204", "M201", "M206", "M211"):
            return None
        if head in ("M18", "M84"):
            return "$MD"
        if head == "M17":
            return "$ME"
        if head == "G28":                                 # no end stops: 'home' = back to the zero set at power-on (startup line)
            axes = [a for a in "XYZ" if a in line.upper()[3:]] or ["X", "Y", "Z"]
            return "G0 " + " ".join(f"{a}0" for a in axes)
        return line

    def _to_controller(self, line):
        """(2026-11-21) OUR Z -> the controller's Z: + Z_CONTROLLER_SHIFT_MM on every G0/G1 Z. The program works with Z 0 = the
        brush touching (the Z switch) and negative Z below it; the controller allows only Z 0..50 (M211), so it gets them shifted
        up (and M206 at connection makes its switch read that much). Nothing else is changed."""
        if FIRMWARE == "fluidnc":
            line = self._fluidnc(line)
            if line is None:
                return None
        if not self.zshift or "Z" not in line:
            return line
        head = line.split()[0].upper()
        if head not in ("G0", "G1", "G00", "G01"):
            return line
        import re as _re
        return _re.sub(r"Z(-?\d+(?:\.\d+)?)", lambda m_: f"Z{float(m_.group(1)) + self.zshift:.3f}", line, count=1)

    @staticmethod
    def _is_ok(raw):
        s = raw.strip().lower()
        return s == 'ok' or s.startswith('ok ') or s.startswith('ok\t')

    def send_line(self, line, wait_ok=True, timeout=None):
        line = line.strip()
        if LINE_HOOK and line:
            try: LINE_HOOK(line)
            except Exception: pass
        if not line or line.startswith(';'):
            return ''
        if ';' in line:
            line = line[:line.index(';')].strip()
        if not line:
            return ''
        line = self._to_controller(line)
        if line is None:                                  # a Marlin word FluidNC does not have: not sent, nothing to wait for
            return ''
        bl = self._backlash()
        if bl is not None:                                # (2026-12-06) the play taken up first, then the move shifted
            parts = bl.lines(line)
            for extra in parts[:-1]:
                self._send_raw(extra, True, 60)
            line = parts[-1]
        return self._send_raw(line, wait_ok, timeout)

    def _backlash(self):
        if not hasattr(self, "_bl"):
            bx, by = float(getattr(_SET, "BACKLASH_X_MM", 0) or 0), float(getattr(_SET, "BACKLASH_Y_MM", 0) or 0)
            self._bl = Backlash(bx, by, feed=int(getattr(_SET, "BACKLASH_FEED", 200)),
                                xmax=float(getattr(_SET, "MACHINE_X_MAX", 1e9)), ymax=float(getattr(_SET, "MACHINE_Y_MAX", 1e9))) if (bx or by) else None
        return self._bl

    def _send_raw(self, line, wait_ok=True, timeout=None):
        if timeout is None:
            cmd = line.split()[0].upper()
            if cmd in ("G28", "G29", "M400", "G4"): timeout = 120
            elif cmd in ("G0", "G1"):               timeout = max(self.timeout, 30)
            elif cmd in ("G2", "G3", "G02", "G03"):  timeout = 120     # an arc: FluidNC answers when its many pieces fit the buffer
            else:                                   timeout = self.timeout
        with self._lock:
            if VERBOSE: print(f"  >> {line}")
            self._log.append(f">> {line}")
            self.ser.write((line + '\n').encode('ascii'))
            if not wait_ok:
                return ''
            resp, deadline, got_ok = [], time.time() + timeout, False
            while time.time() < deadline:
                try:
                    raw = self.ser.readline().decode('ascii', errors='replace').strip()
                except Exception as e:
                    print(f"  Serial read error: {e}"); break
                if not raw: continue
                self._log.append(f"<< {raw}")
                if VERBOSE: print(f"  << {raw}")
                if raw.lower().startswith(('error', '!!')):
                    self.last_error = raw
                    print(f"  MACHINE ERROR: {raw}"); got_ok = True; break
                if self._is_ok(raw):
                    self.ok_seen = True
                    resp.append(raw); got_ok = True; break
                if not any(p.match(raw) for p in _IGNORE):
                    resp.append(raw)
            if not got_ok:
                if not getattr(self, 'ok_seen', False):
                    raise SystemExit('STOPPED: the machine gave no answer at all (no ok to the first command). '
                                     'Check the power, that no other program has COM9 open, and the baud rate. Nothing was moved.')
                print(f"  WARNING: no ok for {line!r} within {timeout}s — check baud (115200 / 250000)")
            return '\n'.join(resp)

    def query(self, cmd, timeout=None):
        return self.send_line(cmd, True, timeout or self.timeout)

    def lift_to_safe(self):     self.send_line(f"G0 Z{max(HOME_LIFT_Z, safe_z()):.3f} F3000")   # over every container: next X and Y home
    def flush_motion(self):     self.send_line("M400", timeout=120)
    def wait_motion_complete(self): self.flush_motion(); return True
    def send_stroke(self, lines):
        for l in lines: self.send_line(l)

    def home_z(self):
        print("  Homing Z..."); self.send_line("G28 Z", timeout=60); self.lift_to_safe()
    def home_xy(self):
        print("  Homing XY..."); self.send_line("G28 XY", timeout=60)
    def home_all(self):
        if str(getattr(_SET, "HOME", "")) == "stall":     # (2026-12-06) no end stops: drive into the frame's ends, zero there
            return self.home_stall()
        self.home_z(); self.home_xy()

    def home_stall(self):
        """the openBrushograph without end stops: HOME_STALL_XY_MM towards -X -Y (the small steppers just slip at the frame),
        HOME_STALL_Z_MM in Z, and zero there. Repeatable to the frame, every job starts from the same corner."""
        xy = float(getattr(_SET, "HOME_STALL_XY_MM", 150))
        z = getattr(_SET, "HOME_STALL_Z_MM", None)                 # None: Z is NOT driven into a stop (a brush is in)
        lift = float(getattr(_SET, "HOME_LIFT_Z", 12))
        f, fz = int(getattr(_SET, "HOME_STALL_FEED", 800)), int(getattr(_SET, "HOME_STALL_FEED_Z", 300))
        print(f"  Homing by the frame: brush up to Z {lift:g}, {xy:g} mm to -X -Y, X/Y zero there" + (f"; Z {z:g} mm, Z zero" if z is not None else ""))
        seq = ["$X", "G90", f"G0 Z{lift:g} F{fz}", "G91", f"G0 X{-xy:g} Y{-xy:g} F{f}", "G4 P0.01"]
        if z is not None:
            seq += [f"G0 Z{float(z):g} F{fz}", "G4 P0.01"]
        seq += ["G90", "G10 L20 P0 X0 Y0" + (" Z0" if z is not None else "")]
        for l in seq:
            self._send_raw(l, True, 120)
        bl = self._backlash()
        if bl is not None:
            bl.reset(0.0, 0.0)

    def set_absolute(self): self.send_line("G90")
    def set_units_mm(self): self.send_line("G21")


def clear_all_mm():
    """How far over the PAPER the brush must be to pass over every container on the board (the cups' rims and the rinse
    container's, each with its clearance): every sideways move away from the paper happens at least this high."""
    import settings as S
    hs = []
    if getattr(S, "CUP_FILE", "cups.json") is not None:
        hs.append(float(getattr(S, "CUP_RIM_MM", 27.0)) + float(getattr(S, "CUP_CLEAR_MM", 6.0)))
    if getattr(S, "RINSE_FILE", "rinse.json") is not None:
        hs.append(float(getattr(S, "RINSE_BOX_MM", (180.0, 20.0, 29.0))[2]) + float(getattr(S, "RINSE_CLEAR_MM", 6.0)))
    return max(hs) - float(getattr(S, "RINSE_PAPER_MM", 0.3)) if hs else 0.0


def safe_z(touch=None):
    """Machine Z over every container, for a brush touching the paper at `touch` (TOUCH_Z when not known yet)."""
    import settings as S
    return float(S.TOUCH_Z if touch is None else touch) + clear_all_mm()


def open_machine(home=True, quiet=True):
    """Connects, sets absolute mm, and (unless home=False) homes: Z first, a lift to HOME_LIFT_Z, then XY. Returns the machine."""
    global VERBOSE
    if quiet:
        VERBOSE = False                                            # do not print every G-code line
    m = LerdgeSerial()
    m.connect()
    m.set_absolute()
    m.set_units_mm()
    if home:
        m.home_all()
    return m


def park(machine, x, y, z_lift, feed=FEED_TRAVEL, accel=ACCEL_TRAVEL, timeout=60):
    """Lift to z_lift (machine Z) and go to X Y at travel speed AND travel acceleration. A stroke runs with the (low) painting
    acceleration; without restoring the travel acceleration the way out takes about twice as long, and a wet stroke dries meanwhile."""
    machine.send_line("M400")
    machine.send_line(f"M204 P{accel} T{accel}")
    machine.send_line(f"G0 Z{z_lift:.3f} F3000")
    machine.send_line(f"G0 X{x:.3f} Y{y:.3f} F{feed}", timeout=timeout)
