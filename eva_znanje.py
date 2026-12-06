"""eva_znanje.py - what EVA knows when she talks (2026-12-06), all LOCAL: the character sheet, Dominik's pictorial theory
(the Likovne besede article), the notes on the foundational works (Klee, Wertheimer, Kandinsky, Koffka, Chevreul, Signac,
Leonardo) and Leonardo's Treatise itself. For every question only the few paragraphs that fit it go to the language model.

    python eva_znanje.py "why does the far look bluish"      the paragraphs it would use
    answer(question, state) -> a short spoken answer from the local language model (Ollama: LLM_URL, LLM_MODEL in settings)
Nothing leaves the studio's own network (the lexicon and the theory are private)."""
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DOC = r"C:\Users\Dominik\Documents"
SOURCES = [os.path.join(HERE, "character", "character_sheet.md"),
           os.path.join(DOC, "likovne besede", "Teorija", "Mahnic_Likovna_teorija_za_copicografijo_LB_v27.docx")]
SOURCES += [os.path.join(DOC, "likovni leksikon", "temeljna_dela", f) for f in
            ("01_Klee_Paedagogisches_Skizzenbuch.md", "02_Wertheimer_zakoni_organizacije.md", "03_Kandinsky_Punkt_und_Linie.md",
             "04_Koffka_Principles_of_Gestalt_Psychology.md", "05_Chevreul_Contraste_simultane.md", "06_Signac_De_Delacroix.md",
             "07_Leonardo_Traktat_o_slikarstvu.md", "leonardo_traktat_o_slikarstvu_rigaud.txt")]
_CHUNKS = []


def _text(path):
    if path.endswith(".docx"):
        import docx
        return "\n\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())
    return open(path, encoding="utf-8", errors="replace").read()


def chunks():
    """the sources in pieces of about 900 characters (by paragraph), each with its source's name."""
    if not _CHUNKS:
        for f in SOURCES:
            if not os.path.isfile(f):
                continue
            name = os.path.splitext(os.path.basename(f))[0]
            cur = ""
            for para in re.split(r"\n\s*\n", _text(f)):
                para = para.strip()
                if not para:
                    continue
                if len(cur) + len(para) > 900 and cur:
                    _CHUNKS.append((name, cur)); cur = ""
                cur = (cur + "\n" + para).strip()
            if cur:
                _CHUNKS.append((name, cur))
    return _CHUNKS


def _words(t):
    return [w for w in re.findall(r"[a-zčšžćđ]{3,}", t.lower()) if w not in STOP]


STOP = set("the and for are was you what why how does with that this from have not but about can your its his her they them "
           "kaj zakaj kako ali kje kdo ter tudi sem sta smo ste pri iz za na in je da se si ne".split())


def search(q, k=4):
    qs = set(w[:6] for w in _words(q))
    if not qs:
        return []
    scored = []
    for name, c in chunks():
        ws = _words(c)
        hit = sum(1 for w in ws if w[:6] in qs)
        if hit:
            scored.append((hit / (len(ws) ** 0.5 + 5) + (0.3 if name == "character_sheet" else 0), name, c))
    scored.sort(reverse=True)
    return [(n, c) for _, n, c in scored[:k]]


def answer(question, state="", history=()):
    import settings as S
    url = str(getattr(S, "LLM_URL", "http://100.115.80.121:11434")).rstrip("/")
    model = str(getattr(S, "LLM_MODEL", "qwen2.5:7b"))
    ctx = "\n\n".join(f"[{n}]\n{c}" for n, c in search(question))
    system = ("You are EVA, the robot arm and the eyes of the Brushograph (Čopičograf), the painting machine of the artist "
              "Dominik Mahnič. You talk with a visitor in the studio. Speak in plain spoken English: one to three short sentences, "
              "no lists, no markdown. The field is brushography, its practitioner a brushographer. Use the notes below when they "
              "fit (Dominik's pictorial theory, Leonardo's Treatise, Klee, Kandinsky, the gestalt laws, Chevreul, Signac). Say "
              "honestly when you do not know. Never invent numbers about the work: only those in 'Now'. When asked what you or the "
              "machine are doing now, say exactly what 'Now' says, in one sentence. Never call it 'machine painting'.\n\n"
              f"Now: {state or 'nothing is being painted'}\n\nNotes:\n{ctx}")
    msgs = [{"role": "system", "content": system}] + list(history)[-6:] + [{"role": "user", "content": question}]
    req = urllib.request.Request(url + "/api/chat", data=json.dumps({"model": model, "messages": msgs, "stream": False,
                                 "options": {"temperature": 0.5, "num_predict": 120}}).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"].strip()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "why is the distance bluish"
    print(len(chunks()), "pieces")
    for n, c in search(q):
        print(f"--- {n}\n{c[:300]}")
