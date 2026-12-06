"""eva_glas_server.py - Dominik's voice on domimik's graphics card (2026-12-06). Runs ON DOMIMIK:

    ~/eva_glas/bin/python ~/eva_glas/eva_glas_server.py        (setup_domimik.sh starts it)

XTTS v2 with his voice sample (dominik_ref.wav beside this file), loaded once on the GPU. POST /wav {"text": "..."} ->
the sentence as a WAV (24 kHz). The studio computer's voice_server.py asks here, plays it and keeps it in its cache.
English only; the model's licence (Coqui Public Model License) is non-commercial."""
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["COQUI_TOS_AGREED"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "dominik_ref.wav")
LOCK = threading.Lock()
M = {}


def load():
    import torch
    from TTS.api import TTS
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)
    model = tts.synthesizer.tts_model
    g, s = model.get_conditioning_latents(audio_path=[REF])
    M.update(model=model, g=g, s=s)
    print(f"eva_glas: Dominik's voice ready on {dev} ({time.time() - t0:.0f} s), port 8766", flush=True)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    def do_POST(self):
        try:
            import numpy as np
            import soundfile as sf
            text = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}").get("text", "").strip()
            with LOCK:
                t0 = time.time()
                out = M["model"].inference(text, "en", M["g"], M["s"], temperature=0.7, enable_text_splitting=True)
            buf = io.BytesIO()
            sf.write(buf, np.asarray(out["wav"], dtype=np.float32), 24000, format="WAV")
            print(f"({time.time() - t0:.1f} s) {text[:70]}", flush=True)
            self.send_response(200); self.send_header("Content-Type", "audio/wav"); self.end_headers(); self.wfile.write(buf.getvalue())
        except Exception as e:
            self.send_response(500); self.end_headers(); self.wfile.write(str(e).encode()[:300])


if __name__ == "__main__":
    load()
    ThreadingHTTPServer(("0.0.0.0", 8766), H).serve_forever()
