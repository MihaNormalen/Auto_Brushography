"""eva_govor.py - EVA talks and listens (2026-12-06): speech to speech, in Dominik's own voice.

    python voice_server.py          (its own window: his cloned voice, XTTS; once)
    python eva_govor.py             the conversation (EVA's panel must run: python atelje.py)
    python eva_govor.py --pripravi  say every fixed sentence once into the cache (new sentences take ~18 s on this CPU)
    python eva_govor.py --ne_glej   talk, but do not start EVA looking (she may already be placed by hand)
    python eva_govor.py --mini      the small brushograph: no EVA, no consent, no portraits - talk + the painting's news
                                    (automatic when the machine profile is "mini"; --eva forces the EVA set-up)

EVA explains what happens (the portrait, domimik creating the drawing, the brushograph painting, the end) and ASKS:
the consent, whether to paint the drawing, in which colours, whether a new sheet is on the board. She listens with
Whisper (Slovene or English answers). Commands at any time: pause / pavza, continue / naprej, finish / zakljuci,
EVA stop, what are you doing / kaj delas. Everything goes through EVA's panel (localhost:8095), so its guards hold:
one job at a time, never a job onto a painted sheet. The voice never moves the arm by itself (only 'EVA stop')."""
import json
import os
import queue
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PANEL = "http://127.0.0.1:8095"

L = {   # every sentence EVA says - fixed, so they are made once in his voice and then come at once from the cache
    "hello": "Hello, I am EVA, the eyes of the brushograph. Sit down in front of me, and I will make your portrait.",
    "hello_mini": "Hello, I am the voice of the small brushograph. The camera watches the paper, the brush paints. Ask me anything about brushography, or say pause, continue, finish.",
    "consent": "Before we start: did you read and sign the consent form? Please say yes or no.",
    "no_consent": "Then please read it and sign it first. Say ready when you have.",
    "thanks": "Thank you. Now look at me, and stay still for a moment.",
    "start_look": "I start looking for you.",
    "portrait": "Got you. I took your portrait.",
    "creating": "My computer at home is now creating a drawing from your photo, in the stroke of my author.",
    "why_dsine": "It looks at which way every part of your face turns, so the strokes go around the form, not across it.",
    "drawing_ready": "The drawing is ready. Shall the brushograph paint it? Say yes or no.",
    "which_colour": "In which colours? Say: black, one colour, tutti frutti, colour perspective, or complementary drawing.",
    "which_one": "Which colour? Say: yellow, magenta, blue, green, or black.",
    "tutti": "Tutti frutti: every stroke gets a random colour. The brush is washed between the colours.",
    "space": "Colour perspective: warm and dark colours come forward, cold and light ones go back, like the bluish distance of Leonardo.",
    "komplement": "Complementary drawing: the contours in one colour, the hatching and the details in its opposite.",
    "new_sheet": "First, please put a new sheet of paper on the board, and say ready.",
    "sending": "I am sending it to the brushograph. It will take about twelve minutes.",
    "busy": "The brushograph is still painting. We wait until it is finished.",
    "starts": "The brushograph starts painting.",
    "quarter": "A quarter of the drawing is painted.",
    "half": "Half of the drawing is painted.",
    "three_q": "Three quarters are done.",
    "repair": "Now it looks at the sheet and repairs what is missing.",
    "finished": "The drawing is finished. Thank you for sitting. Please take your sheet, and put a new one on the board.",
    "not_now": "All right, not this one. I will keep looking.",
    "paused": "The brushograph is paused. Say continue when you want it to go on.",
    "continued": "The brushograph goes on.",
    "finishing": "I told the brushograph to finish this sheet.",
    "eva_stop": "I stop moving.",
    "sorry": "Sorry, I did not understand. Please say it again.",
    "idle": "I am looking around, waiting for someone to sit down.",
    "no_brain": "My thinking computer at home is not answering, so I can only do the portrait for now.",
}
WORDS = {   # what an answer means: English and Slovene (Whisper writes what it hears; the first match wins)
    "yes": ("yes", "yeah", "sure", "okay", "ok", "ja", "da", "seveda", "lahko", "prav"),
    "no": ("no", "not", "ne", "nope", "nikar"),
    "ready": ("ready", "done", "pripravljen", "pripravljena", "nov list", "new sheet", "gotov", "zdaj", "now"),
    "pause": ("pause", "pavza", "stop the brush", "ustavi"),
    "continue": ("continue", "go on", "naprej", "nadaljuj"),
    "finish": ("finish", "zaklju", "konec", "koncaj"),
    "eva_stop": ("eva stop", "stop eva", "eva, stop", "eva ustavi"),
    "what": ("what are you doing", "what is happening", "kaj delas", "kaj dela", "kaj se dogaja", "explain", "razlozi"),
    "black": ("black", "crn", "črn", "as drawn", "kot risba"),
    "one": ("one colour", "one color", "eni barvi", "ena barva"),
    "tutti": ("tutti", "frutti", "fruity", "random", "nakljucn"),
    "space": ("perspective", "perspektiv", "space", "prostor", "leonardo"),
    "komplement": ("complement", "komplement", "opposite", "nasprotn"),
    "yellow": ("yellow", "rumen"), "magenta": ("magenta", "pink", "red", "rdec"), "blue": ("blue", "cobalt", "moder", "modr"),
    "green": ("green", "zelen"),
}
HEARD = queue.Queue()
TALK = os.path.join(HERE, "ko", "govor.json")       # for EVA's panel: the state (posluša / govori / razmišlja), the mic level, the chat
TYPED = os.path.join(HERE, "ko", "govor_in.txt")    # ... and what is typed there instead of spoken (one line = one answer)
ST = {"state": "zacenja", "level": 0.0, "thr": 0.0, "chat": [], "t": 0.0}
ST_LOCK = threading.Lock()


def status(state=None, who=None, text=None):
    """writes the conversation's state for the panel (atomic: a temp file, then replace)."""
    with ST_LOCK:
        if state:
            ST["state"] = state
        if who:
            ST["chat"] = (ST["chat"] + [{"who": who, "text": text, "t": time.strftime("%H:%M:%S")}])[-40:]
        try:
            import voice_lab as V
            ST["level"], ST["thr"] = V.LEVEL[0], V.LEVEL[1]
        except Exception:
            pass
        ST["t"] = time.time()
        tmp = TALK + ".tmp"
        try:
            json.dump(ST, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, TALK)
        except Exception:
            pass


def status_loop():
    """the mic level 4x a second, and the answers typed on the panel."""
    while True:
        status()
        try:
            if os.path.isfile(TYPED):
                lines = open(TYPED, encoding="utf-8").read().splitlines()
                os.remove(TYPED)
                for t in lines:
                    if t.strip():
                        status(who="ti", text=t.strip() + "  (natipkano)")
                        HEARD.put(t.strip())
        except Exception:
            pass
        time.sleep(0.25)


def ascii_low(t):
    return t.lower().translate(str.maketrans("čšžćđ", "cszcd"))


def meaning(text, *keys):
    """the first key whose word is in the sentence: phrases anywhere, short words (3 letters or less) only whole,
    longer ones as the start of a word (zelen -> zelena, zelene)."""
    import re
    t = ascii_low(text)
    toks = re.findall(r"[a-z]+", t)
    for k in keys:
        for w in WORDS[k]:
            w = ascii_low(w)
            if (" " in w and w in t) or (len(w) <= 3 and w in toks) or (len(w) > 3 and any(x.startswith(w) for x in toks)):
                return k
    return None


def cached(text):
    import hashlib
    return os.path.isfile(os.path.join(HERE, "voices", "cache", hashlib.sha1(text.encode("utf-8")).hexdigest()[:16] + ".wav"))


def gpu_free(max_s=90):
    """(2026-12-06, user) domimik's graphics card does one thing at a time: while ComfyUI creates a drawing, a NEW sentence
    and the thinking wait (at most max_s). A sentence said before comes from the cache and needs no card."""
    end = time.time() + max_s
    told = False
    while time.time() < end:
        s = panel("/api/state")
        if not (s or {}).get("comfy", 0) > 0:
            return
        if not told:
            status("caka - domimik ustvarja"); told = True
        time.sleep(2)


MUTE = os.path.join(HERE, "ko", "GOVOR_TIHO")     # the panel's 'utisaj': EVA only writes into the chat
NEWS = queue.Queue()                                # (key, time, still) - told by the speaker thread only while still true


def tell(key, still=None):
    """news of what happens: said only if it is still true when its turn comes, and at most 12 s late."""
    NEWS.put((key, time.time(), still))


def teller():
    while True:
        key, t, still = NEWS.get()
        later = []                                   # progress: of several waiting, only the newest is said
        while not NEWS.empty():
            later.append(NEWS.get())
        prog = ("quarter", "half", "three_q", "repair")
        if key in prog and any(k in prog for k, _, _ in later):
            key, t, still = [x for x in later if x[0] in prog][-1]
            later = [x for x in later if x[0] not in prog]
        for x in later:
            NEWS.put(x)
        if time.time() - t > 12 or (still is not None and not still()):
            print(f"   (not said, no longer true: {key})", flush=True)
            continue
        say(key)


def speak(text):
    """ONLY Dominik's voice (voice_server.py): when it does not answer, EVA waits for it - never another voice."""
    if os.path.isfile(MUTE):
        status(None, "eva", text + "  (tiho)")
        print(f"   [EVA tiho] {text}", flush=True)
        return
    if not cached(text):
        gpu_free()
    status("govori", "eva", text)
    print(f"   [EVA] {text}", flush=True)
    req = json.dumps({"text": text}).encode()
    for i in range(60):
        try:
            urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/say", data=req, method="POST"), timeout=300).read()
            break
        except Exception:
            if i == 0:
                print("   (the voice server does not answer - start it: python voice_server.py; waiting)", flush=True)
            time.sleep(3)
    status("poslusa")


def say(key):
    speak(L[key])


HISTORY = []


def talk(text):
    """a free sentence: EVA answers from the local language model with what she knows (eva_znanje.py)."""
    import eva_znanje as Z
    s = panel("/api/state")
    b = (s or {}).get("brusograf", {})
    now = (f"the brushograph is painting ({b.get('busy')}, {b.get('live', '')})" if b.get("busy") else "the brushograph is free") +           (f"; the computer at home is creating {s.get('comfy')} drawing(s) from a portrait" if (s or {}).get("comfy", 0) > 0 else "")
    gpu_free()
    status("razmislja")
    try:
        a = Z.answer(text, now, HISTORY)
    except Exception as e:
        print(f"   (language model: {e})", flush=True)
        say("no_brain")
        return
    HISTORY.extend([{"role": "user", "content": text}, {"role": "assistant", "content": a}])
    speak(a)


def panel(path, body=None):
    try:
        req = urllib.request.Request(PANEL + path, data=None if body is None else json.dumps(body).encode(),
                                     method="GET" if body is None else "POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read() or b"{}")
        except Exception:
            return {"msg": str(e)}
    except Exception as e:
        return {"error": str(e)}


def voice_playing():
    import msvcrt
    p = os.path.join(tempfile.gettempdir(), "copicograf_voice.lock")
    try:
        f = open(p, "a+")
    except OSError:
        return False
    try:
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        return False
    except OSError:
        return True
    finally:
        f.close()


def listener():
    """Whisper on this computer: every sentence heard (not EVA's own voice) goes into HEARD."""
    import voice_lab as V
    V.whisper()
    for x in V.utterances(silence_s=0.8):
        if voice_playing():
            continue
        status("razmislja")
        text, lang = V.transcribe(x)
        status("poslusa")
        if text and len(text.strip()) > 1 and not voice_playing():
            print(f"   [slisano {lang}] {text}", flush=True)
            status(who="ti", text=text)
            HEARD.put(text)


def command(text):
    """the commands that hold at any time -> True when the sentence was one."""
    k = meaning(text, "eva_stop", "pause", "continue", "finish", "what")
    if k == "eva_stop":
        panel("/api/eva", {"cmd": "stop"}); say("eva_stop")
    elif k == "pause":
        panel("/api/bruso", {"cmd": "pavza"}); say("paused")
    elif k == "continue":
        panel("/api/bruso", {"cmd": "naprej"}); say("continued")
    elif k == "finish":
        panel("/api/bruso", {"cmd": "koncaj"}); say("finishing")
    elif k == "what":
        s = panel("/api/state")
        b = (s or {}).get("brusograf", {})
        say("busy" if b.get("busy") else ("creating" if (s or {}).get("comfy", 0) > 0 else "idle"))
    return k is not None


def ask(key, *answers, wait_s=40):
    """says the question and waits for one of the answers (a command in between is done and the question stands)."""
    for _ in range(3):
        say(key)
        while not HEARD.empty():
            HEARD.get()
        end = time.time() + wait_s
        while time.time() < end:
            try:
                t = HEARD.get(timeout=1)
            except queue.Empty:
                continue
            k = meaning(t, *answers)
            if k:
                return k
            if not command(t):
                talk(t)                                           # a question in between: answered, then the question stands
                say(key)
        key = key
    return None


def paint_flow(s, portrait, drawing):
    """the drawing is ready: ask, choose the colours, check the sheet, send."""
    if ask("drawing_ready", "yes", "no") != "yes":
        say("not_now"); return
    how = ask("which_colour", "black", "one", "tutti", "space", "komplement") or "black"
    barva = ""
    cups = (s.get("brusograf") or {}).get("cups", [])
    if how == "one":
        c = ask("which_one", "yellow", "magenta", "blue", "green", "black") or "black"
        name = {"yellow": "yellow", "magenta": "magenta", "blue": "cobalt blue", "green": "green", "black": "black"}[c]
        hit = [x for x in cups if x["name"] == "opaque " + name] or [x for x in cups if x["name"] == name]
        barva = str(hit[0]["n"]) if hit else ""
    elif how in ("tutti", "space", "komplement"):
        say(how)
        barva = {"tutti": "tutti", "space": "prostor", "komplement": "komplement"}[how]
    s = panel("/api/state")
    if not (s.get("brusograf") or {}).get("armed", True):
        if ask("new_sheet", "ready", "yes") is None:
            say("not_now"); return
        panel("/api/bruso", {"cmd": "nov_list"})
    r = panel("/api/posli", {"file": portrait, "kaj": "risba", "risba": drawing, "min": 12, "barva": barva, "vrsta": "opaque", "nacin": ""})
    print("   panel:", r.get("msg") or r, flush=True)
    say("sending" if "poslano" in str(r.get("msg", "")) else "busy")


def is_mini():
    """the small brushograph (no EVA, a fixed camera): --mini, or the machine profile is "mini"; --eva = the EVA set-up anyway."""
    if "--eva" in sys.argv:
        return False
    if "--mini" in sys.argv:
        return True
    try:
        import settings as S
        return getattr(S, "STROJ", None) == "mini"
    except Exception:
        return False


MINI = is_mini()


def main():
    if "--pripravi" in sys.argv:                  # every sentence once into the cache, SILENTLY (~18 s each the first time)
        for k, t in L.items():
            req = urllib.request.Request("http://127.0.0.1:8765/say", data=json.dumps({"text": t, "play": False}).encode(), method="POST")
            t0 = time.time(); urllib.request.urlopen(req, timeout=300).read(); print(f"{k}: {time.time() - t0:.0f} s", flush=True)
        return
    if "error" in panel("/api/state"):
        sys.exit("EVA's panel does not answer at localhost:8095 - start it first: python atelje.py")
    threading.Thread(target=listener, daemon=True).start()
    threading.Thread(target=status_loop, daemon=True).start()
    threading.Thread(target=teller, daemon=True).start()
    status("zacenja", "eva", "(pogovor se je zacel)")
    if MINI:                                                   # (2026-12-08) the mini: a fixed camera, no EVA, no people photographed
        say("hello_mini")                                      # -> no consent, no looking, no portraits; talk + the painting's news
    else:
        say("hello")
        while ask("consent", "yes", "no") != "yes":
            ask("no_consent", "ready", "yes", wait_s=180)
        say("thanks")
    st = panel("/api/state")                                   # starting the conversation = EVA may look (the panel's 'glej okoli')
    if not MINI and not st.get("pogled") and "--ne_glej" not in sys.argv:
        say("start_look")
        print("   panel:", panel("/api/eva", {"cmd": "start", "arg": "0"}).get("msg"), flush=True)
    seen = set(); told_creating = set(); offered = set(); was_busy = ""; marks = set()
    first = panel("/api/state")
    seen.update(first.get("portraits", [])[:1])                    # what was there before we started is not 'new'
    while True:
        try:
            t = HEARD.get(timeout=2)
            if not command(t):
                talk(t)
        except queue.Empty:
            pass
        s = panel("/api/state")
        if "error" in s:
            continue
        ports, jobs, b = s.get("portraits", []), s.get("jobs", []), s.get("brusograf", {})
        if MINI:
            ports, jobs = [], []                                   # no EVA portraits on the mini
        if ports and ports[0] not in seen:
            seen.add(ports[0]); tell("portrait")
        p = ports[0] if ports else None
        if p and p not in told_creating and any(j.get("portrait") == p and j.get("state") == "running" for j in jobs):
            pp = p
            still = lambda: any(j.get("portrait") == pp and j.get("state") == "running" for j in panel("/api/state").get("jobs", []))
            told_creating.add(p); tell("creating", still); tell("why_dsine", still)
        done = next((j for j in jobs if j.get("portrait") == p and j.get("out")), None) if p else None
        if done and p not in offered and not b.get("busy"):
            offered.add(p); paint_flow(s, p, done["out"])
        busy = b.get("busy", "")
        if busy and not was_busy:
            tell("starts", lambda: bool(panel("/api/state").get("brusograf", {}).get("busy"))); marks = set()
        if busy:
            try:
                live = json.load(open(os.path.join(HERE, "ko", "live_status.json"), encoding="utf-8"))
                f = live["line"] / max(1, live["lines"])
                for lim, key in ((0.25, "quarter"), (0.5, "half"), (0.75, "three_q"), (0.999, "repair")):
                    if f >= lim and key not in marks:
                        marks.add(key); tell(key, lambda: bool(panel("/api/state").get("brusograf", {}).get("busy"))); break
            except Exception:
                pass
        if was_busy and not busy:
            tell("finished", lambda: not panel("/api/state").get("brusograf", {}).get("busy"))
        was_busy = busy


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nEVA: bye")
