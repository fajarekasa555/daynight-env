#!/usr/bin/env bash
# Membuat virtual environment lengkap (Python 3.12 disarankan)
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r deploy/requirements.txt -r training/requirements-train.txt -r requirements-tools.txt
echo "Selesai. Aktifkan dengan: source .venv/bin/activate"
