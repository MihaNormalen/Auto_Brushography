#!/bin/bash
# setup_domimik.sh - EVA's brain and voice on domimik (2026-12-06). Run ON DOMIMIK, once:  bash ~/eva_glas/setup_domimik.sh
# 1) Ollama + qwen2.5:7b (the local language model EVA talks with), reachable from the studio (port 11434)
# 2) Dominik's voice (XTTS v2) on the graphics card, in its own Python environment ~/eva_glas (not ComfyUI's), port 8766
set -e
cd ~/eva_glas

echo "=== 1/2 Ollama ==="
if ! command -v ollama >/dev/null; then curl -fsSL https://ollama.com/install.sh | sh; fi
sudo mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_HOST=0.0.0.0"\n' | sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart ollama
sleep 3
ollama pull qwen2.5:7b

echo "=== 2/2 the voice (XTTS on the GPU) ==="
if [ ! -x ~/eva_glas/bin/python ]; then python3 -m venv ~/eva_glas; fi
~/eva_glas/bin/pip install -q -U pip
~/eva_glas/bin/pip install -q torch==2.8.0 torchaudio==2.8.0 coqui-tts soundfile
pkill -f "eva_glas/eva_glas_server.py" 2>/dev/null || true
nohup ~/eva_glas/bin/python ~/eva_glas/eva_glas_server.py > ~/eva_glas/server.log 2>&1 &
echo "voice server starting (first time it downloads the model, ~2 GB): tail -f ~/eva_glas/server.log"
echo "after a restart of domimik start it again with:"
echo "  nohup ~/eva_glas/bin/python ~/eva_glas/eva_glas_server.py > ~/eva_glas/server.log 2>&1 &"
