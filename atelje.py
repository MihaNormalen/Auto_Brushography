"""atelje.py - one start for the studio (2026-12-06): EVA's panel in its own window, the panel in the browser, ComfyUI checked,
and the brushograph's commands shown. EVA and the brushograph stay separate programs (each can also be started alone).

    python atelje.py

The paths are in PATHS below - the only place to change when the system moves to another folder or computer."""
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser

PATHS = {
    "brusograf": os.path.dirname(os.path.abspath(__file__)),     # this folder (color_paint.py, eva_portret.py ...)
    "eva": r"C:\py\eva",                                         # EVA's folder (eva_panel.py)
}
PANEL_URL = "http://localhost:8090/"


def comfy_ok():
    sys.path.insert(0, PATHS["brusograf"])
    import settings as S
    url = str(getattr(S, "COMFY_URL", "")).rstrip("/")
    try:
        urllib.request.urlopen(url + "/system_stats", timeout=6).read()
        return f"ComfyUI answers ({url})"
    except Exception:
        return f"ComfyUI does NOT answer ({url}) - switch on the computer at home (domimik)"


def panel_running():
    try:
        urllib.request.urlopen(PANEL_URL, timeout=2).read()
        return True
    except Exception:
        return False


def main():
    print("ATELJE - EVA and the brushograph\n")
    if panel_running():
        print(f"EVA's panel is already running: {PANEL_URL}")
    else:
        panel = os.path.join(PATHS["eva"], "eva_panel.py")
        if os.path.isfile(panel):
            subprocess.Popen([sys.executable, panel], cwd=PATHS["eva"], creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            print(f"EVA's panel started in its own window ({panel})")
            for _ in range(20):
                if panel_running():
                    break
                time.sleep(1)
        else:
            print(f"EVA's panel not found: {panel}")
    # (2026-12-06) EVA's voice and conversation start too, each in its own window (mute her on the panel: 'utisaj')
    new = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    try:
        urllib.request.urlopen("http://127.0.0.1:8765/", timeout=2).read()
        print("Dominik's voice (voice_server.py) is already running")
    except Exception:
        subprocess.Popen([sys.executable, "voice_server.py"], cwd=PATHS["brusograf"], creationflags=new)
        print("Dominik's voice started in its own window (voice_server.py)")
    try:
        import json as _j
        g = _j.load(open(os.path.join(PATHS["brusograf"], "ko", "govor.json"), encoding="utf-8"))
        talking = time.time() - g.get("t", 0) < 5
    except Exception:
        talking = False
    if talking:
        print("EVA's conversation (eva_govor.py) is already running")
    elif panel_running():
        subprocess.Popen([sys.executable, "eva_govor.py"], cwd=PATHS["brusograf"], creationflags=new)
        print("EVA's conversation started in its own window (eva_govor.py) - she asks for the consent first")
    if panel_running():
        webbrowser.open(PANEL_URL)
    print(comfy_ok())
    print("""
THE BRUSHOGRAPH (in this terminal, in the folder %s):
  python eva_portret.py --nacin "komplementarna podslikava, volumen"   EVA's chosen portrait -> a new sheet
  python color_paint.py paint N                                       go on with pass N after a stop
  python slovar.py                                                    the words for --nacin
TALKING (speech to speech, in Dominik's voice):
  python voice_server.py      (own window, once: the cloned voice, ~1 min to load)
  python eva_govor.py         EVA asks, explains and listens (pause, continue, finish, EVA stop, what are you doing)
Pause the machine: create the file ko\\PAUSE (delete it to go on). Finish: create ko\\FINISH.""" % PATHS["brusograf"])


if __name__ == "__main__":
    main()
