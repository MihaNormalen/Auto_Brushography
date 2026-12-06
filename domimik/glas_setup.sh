#!/bin/bash
# glas_setup.sh - only Dominik's voice on domimik's GPU (2026-12-06), no sudo. Run with nohup, so a dropped SSH does not stop it:
#   ssh domimik@100.115.80.121 "nohup bash ~/eva_glas/glas_setup.sh > ~/eva_glas/setup.log 2>&1 &"
#   ssh domimik@100.115.80.121 "tail -5 ~/eva_glas/setup.log"
set -e
cd ~/eva_glas
echo "=== the voice environment ($(date +%H:%M)) ==="
if [ ! -x ~/eva_glas/bin/python ]; then python3 -m venv ~/eva_glas; fi
~/eva_glas/bin/pip install -U pip
~/eva_glas/bin/pip install torch==2.8.0 torchaudio==2.8.0 coqui-tts soundfile
echo "=== installed ($(date +%H:%M)); starting the voice server (first start downloads the model, ~2 GB) ==="
pkill -f "eva_glas/eva_glas_server.py" 2>/dev/null || true
exec ~/eva_glas/bin/python ~/eva_glas/eva_glas_server.py
